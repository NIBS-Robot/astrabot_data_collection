use anyhow::{Context, Result};
use dashmap::{DashMap, DashSet};
use dora_node_api::arrow::array::ArrayRef;
use dora_node_api::Parameter;
use dora_node_api::{
    arrow::array::StringArray, dora_core::config::DataId, DoraNode, Event, EventStream,
    MetadataParameters,
};
use futures::StreamExt;
use livekit::prelude::*;
use livekit::webrtc::{
    prelude::*, video_stream::native::NativeVideoStream, video_track::RtcVideoTrack,
};
use livekit_dora_bridge::{config::BridgeConfig, processors, utils::FpsTracker};
#[cfg(feature = "trace")]
use opentelemetry::global::{self, BoxedTracer};
#[cfg(feature = "metrics")]
use opentelemetry::metrics::Meter;
use opentelemetry::trace::TraceContextExt;
#[cfg(feature = "trace")]
use opentelemetry::trace::{self, Tracer};
#[cfg(any(feature = "trace", feature = "metrics"))]
use opentelemetry::{InstrumentationScope, KeyValue};
use robot_learning_rust::otel::{self, metrics::NetworkMetricsReporter};
use rxing::common::HybridBinarizer;
use rxing::{BinaryBitmap, DecodeHints, Luma8LuminanceSource, MultiFormatReader};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::sync::{broadcast, Mutex, RwLock};
use tracing::{debug, error, info, warn};

/// A subscriber for LiveKit events
///
/// This subscriber is responsible for receiving data from LiveKit and sending it to the node.
/// It also handles text streams and video streams.
///
/// # Fields
///
/// * `config` - The configuration for the subscriber
/// * `room` - The LiveKit room
/// * `node` - The node to send the data to
/// * `requested_outputs` - The outputs of the node
/// * `processed_data` - The data that has been processed, kept for record
/// * `fps_trackers` - The fps trackers for the video streams
/// * `shutdown_tx` - The sender for the shutdown signal
///
pub struct DoraLivekitSubscriber {
    config: BridgeConfig,
    room: Option<Room>,
    node: Arc<Mutex<DoraNode>>,
    requested_outputs: Arc<DashSet<String>>,
    processed_data: Arc<DashSet<String>>,
    fps_trackers: Arc<DashMap<String, FpsTracker>>,
    shutdown_tx: broadcast::Sender<()>,
    current_owner: Arc<Mutex<Option<String>>>,
    last_activity: Arc<Mutex<Option<Instant>>>,
    lease_timeout: Duration,
    #[cfg(feature = "trace")]
    tracer: BoxedTracer,
    #[cfg(feature = "metrics")]
    #[allow(dead_code)]
    meter: Meter,
    #[cfg(feature = "metrics")]
    #[allow(dead_code)]
    network_metrics_reporter: Option<NetworkMetricsReporter>,
    media_server_time: Arc<RwLock<Option<(u128, Instant)>>>,
}

impl DoraLivekitSubscriber {
    fn new(config: BridgeConfig, node: DoraNode) -> Result<Self> {
        let requested_outputs = Arc::new(Self::get_requested_outputs(&node)?);
        let (shutdown_tx, _) = broadcast::channel(1);

        #[cfg(any(feature = "trace", feature = "metrics"))]
        let scope = InstrumentationScope::builder("subscriber")
            .with_attributes(vec![KeyValue::new(
                "service.name",
                "livekit-dora-bridge-subscriber",
            )])
            .build();

        Ok(Self {
            config,
            room: None,
            node: Arc::new(Mutex::new(node)),
            requested_outputs,
            processed_data: Arc::new(DashSet::new()),
            fps_trackers: Arc::new(DashMap::new()),
            shutdown_tx,
            current_owner: Arc::new(Mutex::new(None)),
            last_activity: Arc::new(Mutex::new(None)),
            lease_timeout: Duration::from_secs(30),
            #[cfg(feature = "trace")]
            tracer: global::tracer_with_scope(scope.clone()),
            #[cfg(feature = "metrics")]
            meter: global::meter_with_scope(scope.clone()),
            #[cfg(feature = "metrics")]
            network_metrics_reporter: Some(NetworkMetricsReporter::new(
                global::meter_with_scope(scope.clone()),
                Duration::from_secs(5),
            )),
            media_server_time: Arc::new(RwLock::new(None)),
        })
    }

    /// Get the outputs of the node from the dataflow descriptor
    ///
    /// This is used to determine which topics/channels the node is subscribed to
    ///
    /// # Arguments
    ///
    /// * `node` - The node to get the outputs for
    ///
    fn get_requested_outputs(node: &DoraNode) -> Result<DashSet<String>> {
        let dataflow_descriptor = node.dataflow_descriptor();

        let node_id = node.id();

        let node_config = dataflow_descriptor
            .nodes
            .iter()
            .find(|n| n.id.to_string() == node_id.to_string())
            .context(format!("Node with id {node_id} not found in dataflow"))?;

        let outputs = DashSet::from_iter(
            node_config
                .custom
                .clone()
                .unwrap()
                .run_config
                .outputs
                .iter()
                .map(|o| o.to_string()),
        );

        info!(
            "Subscribing to the following topics/channels: {:?}",
            outputs
        );
        Ok(outputs)
    }

    /// Handle incoming LiveKit room events
    ///
    /// # Arguments
    /// * `event` - The room event to handle
    ///
    /// # Returns
    /// * `bool` - Whether to continue running the subscriber
    async fn handle_room_event(&self, event: RoomEvent) {
        match event {
            RoomEvent::Connected {
                participants_with_tracks,
            } => {
                info!("Room connected successfully");
                debug!("Participants with tracks: {:?}", participants_with_tracks);

                // Register RPC methods after room is connected
                self.register_rpc_methods();
            }
            RoomEvent::Disconnected { reason } => {
                warn!("Room disconnected: {:?}", reason);
            }
            RoomEvent::TrackSubscribed {
                track,
                publication: _,
                participant: _,
            } => {
                match track {
                    RemoteTrack::Video(video_track) => {
                        debug!("Video track discovered: {:?}", video_track);
                        if !self.requested_outputs.contains(&video_track.name())
                            && video_track.name() != "timestamp_us"
                        {
                            // Skip this track since it's not in requested outputs
                            return;
                        }

                        let rtc_track = video_track.rtc_track();
                        let node = self.node.clone();
                        let fps_trackers = self.fps_trackers.clone();
                        let media_server_time = self.media_server_time.clone();
                        let shutdown_rx = self.shutdown_tx.subscribe();
                        tokio::spawn(async move {
                            if let Err(e) = Self::process_video_stream(
                                video_track.name(),
                                rtc_track,
                                node,
                                fps_trackers,
                                shutdown_rx,
                                media_server_time,
                            )
                            .await
                            {
                                error!("Error processing video stream: {}", e);
                            }
                        });
                    }
                    RemoteTrack::Audio(audio_track) => {
                        // do nothing
                        debug!("Audio track discovered: {:?}", audio_track);
                    }
                }
            }
            RoomEvent::DataReceived {
                payload,
                topic,
                kind,
                participant,
            } => {
                debug!("Received data from participant: {:?}", participant);
                // if let Some(participant) = participant {
                // let current_owner = self.current_owner.lock().await;
                // if participant.identity().to_string() == *current_owner.as_ref().unwrap_or(&"".to_string()) {
                //     drop(current_owner); // Release the lock before acquiring the next one
                //     *self.last_activity.lock().await = Some(Instant::now());
                // } else {
                //     // Do not process data from other participants that are not the current owner
                //     warn!("Not ready to receive teleop data");
                //     return;
                // }
                // }

                let topic = topic.unwrap_or("None".to_string());

                debug!(
                    "Received {} data for topic: {}",
                    match kind {
                        DataPacketKind::Reliable => "reliable",
                        DataPacketKind::Lossy => "lossy",
                    },
                    topic
                );

                // lossy size check
                if kind == DataPacketKind::Lossy && payload.len() > 1300 {
                    warn!("Payload is exceeding the recommended size of 1300 bytes for lossy data: {}", payload.len());
                }

                if let Err(e) = self.process_data(&topic, &payload).await {
                    error!("Error processing data for topic {}: {}", topic, e);
                }
            }
            RoomEvent::TextStreamOpened {
                reader: _,
                topic,
                participant_identity: _,
            } => {
                debug!("Received text stream for topic: {}", topic);
                if self.requested_outputs.contains(&topic) {
                    warn!("Text stream are not handled by the subscriber");
                }
            }
            _ => {}
        }
    }

    /// Process a video stream
    ///
    /// # Arguments
    /// * `rtc_track` - The video track to process
    /// * `node` - The node to send the video frame to
    /// * `fps_trackers` - The fps trackers to update
    /// * `shutdown_rx` - The receiver for the shutdown signal
    async fn process_video_stream(
        topic: String,
        rtc_track: RtcVideoTrack,
        node: Arc<Mutex<DoraNode>>,
        fps_trackers: Arc<DashMap<String, FpsTracker>>,
        mut shutdown_rx: broadcast::Receiver<()>,
        media_server_time: Arc<RwLock<Option<(u128, Instant)>>>,
    ) -> Result<()> {
        info!("Processing video stream for topic: {}", topic);
        fps_trackers.insert(topic.clone(), FpsTracker::new());

        let mut video_stream = NativeVideoStream::new(rtc_track);

        let data_id = DataId::from(topic.to_string());

        #[cfg(feature = "trace")]
        let tracer = global::tracer("livekit-dora-bridge-subscriber");

        loop {
            tokio::select! {
                    _ = shutdown_rx.recv() => {
                        info!("Shutting down video stream for topic: {}", topic);
                        return Ok(());
                    }
                    Some(video_frame) = video_stream.next() => {

                        #[cfg(feature = "trace")]
                        let cx = opentelemetry::Context::current_with_span(tracer
                                .span_builder("process_video_stream")
                                .with_attributes(vec![
                                    KeyValue::new("video.topic", topic.to_string()),
                                    KeyValue::new("video.timestamp_us.recv", video_frame.timestamp_us),
                                    // TODO (C.C): consider creating a metric for this
                                    // KeyValue::new(
                                    //     "video.latency_us",
                                    //     SystemTime::now()
                                    //         .duration_since(SystemTime::UNIX_EPOCH + Duration::from_micros(video_frame.timestamp_us as u64))
                                    //         .unwrap_or(Duration::from_secs(0))
                                    //         .as_micros() as i64,
                                    // ),
                                    KeyValue::new("video.width", video_frame.buffer.width() as i64),
                                    KeyValue::new("video.height", video_frame.buffer.height() as i64),
                                ])
                                .start(&tracer));

                        debug!("received video frame from topic: {topic} - {video_frame:#?}");

                        let width = video_frame.buffer.width();
                        let height = video_frame.buffer.height();
                        let mut data = vec![0u8; (width * height * 4) as usize];
                        video_frame.buffer.to_argb(
                            // HACK (C.C): this is actually RGBA for some reason.... bug?
                            VideoFormatType::ABGR,
                            &mut data,
                            width * 4_u32,
                            width as i32,
                            height as i32,
                        );

                        // TODO (C.C): refactor this
                        if topic == "timestamp_us" {
                            // only take second index of 4
                            let data = data.chunks_exact(4).map(|chunk| chunk[1]).collect::<Vec<u8>>();
                            let img = image::ImageBuffer::<image::Luma<u8>, Vec<u8>>::from_raw(width, height, data).unwrap();
                            // Create a BinaryBitmap from the grayscale image for decoding

                            let luma_source = Luma8LuminanceSource::new(img.to_vec(), img.width(), img.height());
                            let mut bitmap = BinaryBitmap::new(HybridBinarizer::new(luma_source));
                            let mut reader = MultiFormatReader::default();
                            let hints = DecodeHints{TryHarder: Some(true), ..Default::default()};
                            reader.set_hints(&hints);
                            let result = reader.decode_with_state(&mut bitmap);
                            if let Ok(result) = result {
                                let timestamp_us = result.getText().parse::<u128>().unwrap();
                                media_server_time.write().await.replace((timestamp_us, Instant::now()));
                            } else {
                                warn!("Failed to decode timestamp");
                            }
                        }
                        else {
                            let (data, mut meta_params) = {
                                #[cfg(feature = "trace")]
                                let _encode_span_guard = trace::mark_span_as_active(tracer.start_with_context("encode_dora_image", &cx));

                                processors::image::encode_dora_image_rgb_from_rgba(
                                &data,
                                width as usize,
                                height as usize,
                                None,
                                )
                                .context("Failed to encode video frame to dora image")?
                            };

                            if let Some((server_time_us, client_time)) = *media_server_time.read().await {
                                let timestamp_us = Instant::now().duration_since(client_time).as_micros() + server_time_us;
                                meta_params.insert(
                                    "timestamp_us".to_string(),
                                    Parameter::String(timestamp_us.to_string()),
                                );
                                #[cfg(feature = "trace")]
                                cx.span().set_attributes(vec![
                                    KeyValue::new("video.timestamp_us", timestamp_us as i64),
                                    KeyValue::new("video.latency_us", SystemTime::now().duration_since(SystemTime::UNIX_EPOCH + Duration::from_micros(timestamp_us as u64)).unwrap_or(Duration::from_secs(0)).as_micros() as i64),
                                ]);
                            }

                            let mut node = node.lock().await;
                            {
                                #[cfg(feature = "trace")]
                                let _send_output_span_guard = trace::mark_span_as_active(tracer.start_with_context("send_output", &cx));
                                node.send_output(data_id.clone(), meta_params, data)
                                .unwrap();
                            }

                            if let Some(mut tracker) = fps_trackers.get_mut(&topic) {
                                tracker.update(&topic, "Receiving");
                            }
                        }


                        #[cfg(feature = "trace")]
                        cx.span().end();
                    }
            }
        }
    }

    /// Process a data packet
    ///
    /// # Arguments
    /// * `topic` - The topic of the data packet
    /// * `payload` - The payload of the data packet
    async fn process_data(&self, topic: &str, payload: &[u8]) -> Result<()> {
        match topic {
            topic if self.requested_outputs.contains(topic) => {
                if !self.processed_data.contains(topic) {
                    self.processed_data.insert(topic.to_string());
                    info!("First time processing data for topic: {}", topic);
                }
                self.send_data(topic, payload).await
            }
            _ => Ok(()),
        }
    }

    /// Send a data packet to the node
    ///
    /// # Arguments
    /// * `topic` - The topic of the data packet
    /// * `payload` - The payload of the data packet
    async fn send_data(&self, topic: &str, payload: &[u8]) -> Result<()> {
        #[cfg(feature = "trace")]
        let _span_guard = trace::mark_span_as_active(
            self.tracer
                .span_builder("process_data")
                .with_attributes(vec![
                    KeyValue::new("data.topic", topic.to_string()),
                    KeyValue::new("data.length", payload.len() as i64),
                ])
                .start(&self.tracer),
        );

        // TODO (C.C): this logic is currently hardcoded for teleop
        let (data, timestamp) = {
            #[cfg(feature = "trace")]
            let _span_guard = trace::mark_span_as_active(self.tracer.start("decode_data"));

            if topic.starts_with("teleop") {
                // Convert bytes to UTF-8 string, handling potential invalid UTF-8
                let string_data = String::from_utf8_lossy(payload).to_string();
                (
                    Arc::new(StringArray::from(vec![string_data])) as ArrayRef,
                    None,
                )
            } else {
                processors::data::deserialize_dora_data(payload)
                    .context("Failed to deserialize dora data")?
            }
        };

        #[cfg(feature = "trace")]
        if let Some(timestamp) = timestamp {
            trace::get_active_span(|span| {
                span.set_attributes(vec![
                    KeyValue::new("data.timestamp", timestamp.to_string()),
                    KeyValue::new(
                        "data.timestamp_us",
                        timestamp.to_duration().as_micros() as i64,
                    ),
                    // TODO (C.C): consider creating a metric for this
                    KeyValue::new(
                        "data.latency_us",
                        SystemTime::now()
                            .duration_since(timestamp.to_system_time())
                            .unwrap_or(Duration::from_secs(0))
                            .as_micros() as i64,
                    ),
                ]);
            });
        }

        {
            #[cfg(feature = "trace")]
            let _span_guard = trace::mark_span_as_active(self.tracer.start("send_output"));

            let mut parameters = MetadataParameters::default();
            if let Some(timestamp) = timestamp {
                parameters.insert(
                    "timestamp_us".to_string(),
                    Parameter::String(timestamp.to_duration().as_micros().to_string()),
                );
            }

            let mut node = self.node.lock().await;
            debug!("Sending data to topic {}: {:?}", topic, &data);

            node.send_output(DataId::from(topic.to_string()), parameters, data)
                .unwrap();
        }

        Ok(())
    }

    /// Connect to the LiveKit room and start event handling
    ///
    /// Establishes a WebSocket connection to the LiveKit server and spawns
    /// a background task to handle room events.
    ///
    /// # Returns
    /// * `UnboundedReceiver<RoomEvent>` - A stream of room events
    ///
    /// # Errors
    /// Returns an error if connection fails or token generation fails
    async fn connect(&mut self) -> Result<UnboundedReceiver<RoomEvent>> {
        let token = self.config.generate_token().await?;
        let url = self.config.websocket_url();

        info!(
            "Connecting to LiveKit room: {} at {}",
            self.config.room_name, url
        );

        let (room, room_events) = Room::connect(&url, &token, RoomOptions::default())
            .await
            .context("Failed to connect to LiveKit")?;

        info!("Successfully connected to room: {}", self.config.room_name);

        self.room = Some(room);

        Ok(room_events)
    }

    fn register_rpc_methods(&self) {
        info!("Attempting to register RPC methods...");

        if let Some(room) = &self.room {
            info!("Room is available, registering RPC methods");

            // Clone the necessary data for the closure
            let current_owner = self.current_owner.clone();
            let last_activity = self.last_activity.clone();

            room.local_participant().register_rpc_method(
                "request_control".to_string(),
                move |data| {
                    let current_owner = current_owner.clone();
                    let last_activity = last_activity.clone();

                    Box::pin(async move {
                        info!(
                            "RPC method 'request_control' called by: {}",
                            data.caller_identity
                        );
                        let mut owner_guard = current_owner.lock().await;
                        let mut activity_guard = last_activity.lock().await;

                        if owner_guard.is_none() {
                            // Send handshake to the caller
                            *owner_guard = Some(data.caller_identity.to_string());
                            *activity_guard = Some(Instant::now());
                            info!("Control granted to: {}", data.caller_identity);
                            Ok("OK".to_string())
                        } else if owner_guard.as_ref().unwrap() == &data.caller_identity.to_string()
                        {
                            *activity_guard = Some(Instant::now());
                            info!("Control renewed for: {}", data.caller_identity);
                            Ok("OK".to_string())
                        } else {
                            // Reject handshake request
                            info!(
                                "Control request rejected for: {} (busy)",
                                data.caller_identity
                            );
                            Ok(format!(
                                "BUSY. Current owner: {}",
                                owner_guard.as_ref().unwrap()
                            ))
                        }
                    })
                },
            );

            let current_owner = self.current_owner.clone();
            let last_activity = self.last_activity.clone();

            room.local_participant().register_rpc_method(
                "release_control".to_string(),
                move |data| {
                    let current_owner = current_owner.clone();
                    let last_activity = last_activity.clone();

                    Box::pin(async move {
                        info!(
                            "RPC method 'release_control' called by: {}",
                            data.caller_identity
                        );
                        let mut owner_guard = current_owner.lock().await;
                        let mut activity_guard = last_activity.lock().await;

                        if owner_guard.is_some()
                            && owner_guard.as_ref().unwrap() == &data.caller_identity.to_string()
                        {
                            *owner_guard = None;
                            *activity_guard = None;
                            info!("Control released by: {}", data.caller_identity);
                            Ok("OK".to_string())
                        } else {
                            info!(
                                "Control release rejected for: {} (not owner)",
                                data.caller_identity
                            );
                            Ok("NOT_OWNER".to_string())
                        }
                    })
                },
            );

            info!("RPC methods 'request_control' and 'release_control' registered successfully");
        } else {
            error!("Cannot register RPC methods: room is not available");
        }
    }

    pub async fn run(&mut self, mut events: EventStream) -> Result<()> {
        info!("Starting LiveKit bridge subscriber");

        // connect to livekit
        let mut room_events = self.connect().await?;

        let mut shutdown_rx = self.shutdown_tx.subscribe();
        let mut lease_interval = tokio::time::interval(Duration::from_secs(5));
        loop {
            tokio::select! {
                event = events.recv_async() => {
                    if let Some(event) = event {
                        match self.handle_dora_event(event).await {
                            Ok(should_continue) => {
                                if !should_continue {
                                    break;
                                }
                            }
                            Err(e) => {
                                error!("Error handling dora event: {}", e);
                            }
                        }
                    }
                },
                event = room_events.recv() => {
                    if let Some(event) = event {
                        self.handle_room_event(event).await;
                    } else {
                        warn!("Room events stream ended");
                        break;
                    }
                },
                _ = lease_interval.tick() => {
                    info!("Lease checker: checking lease");
                    let mut current_owner = self.current_owner.lock().await;
                    let mut last_activity = self.last_activity.lock().await;

                    if let (Some(_owner), Some(last)) = (current_owner.as_ref(), last_activity.as_ref()) {
                        let elapsed = last.elapsed();
                        info!("Lease checker: owner={:?}, last_activity={:?}, elapsed={:?}", current_owner, last_activity, elapsed);
                        if elapsed > self.lease_timeout {
                            *current_owner = None;
                            *last_activity = None;
                            info!("Lease expired, released control");
                        }
                    }
                },
                _ = shutdown_rx.recv() => {
                    info!("Shutting down");
                    break;
                }
            }
        }

        info!("Shutting down LiveKit bridge subscriber");
        self.shutdown_tx
            .send(())
            .context("Failed to send shutdown signal")?;
        Ok(())
    }

    /// Handle incoming Dora events
    ///
    /// # Arguments
    /// * `event` - The dora event to handle
    ///
    /// # Returns
    /// * `bool` - Whether to continue running the subscriber
    async fn handle_dora_event(&mut self, event: Event) -> Result<bool> {
        match event {
            Event::Input { id, .. } if id.as_str() == "stop" => {
                info!("Received stop signal");
                Ok(false)
            }
            Event::Stop => {
                info!("Received stop signal");
                Ok(false)
            }
            _ => Ok(true),
        }
    }
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<()> {
    // DEPRECATION WARNING
    eprintln!("⚠️  DEPRECATION WARNING: This binary (livekit-bridge-subscriber) is deprecated!");
    eprintln!("⚠️  Please use the unified binary instead: livekit-bridge-unified");
    eprintln!("⚠️  Set LIVEKIT_BRIDGE_MODE=subscriber to get the same functionality.");
    eprintln!("⚠️  This binary will be removed in a future version.");
    eprintln!();

    // Load configuration
    let config = BridgeConfig::from_env().context("Failed to load configuration")?;

    // setup tracing log
    let subscriber = otel::get_subscriber(&config.identity);
    let _log_subscriber = tracing::subscriber::set_default(subscriber);

    #[cfg(feature = "trace")]
    otel::init_traces(&config.identity);

    #[cfg(feature = "metrics")]
    otel::init_metrics(&config.identity);

    info!("Starting LiveKit Subscriber with config: {:?}", config);

    // Initialize Dora node
    let (node, events) = DoraNode::init_from_env().expect("Could not init node.");

    // Create and run subscriber
    let mut subscriber = DoraLivekitSubscriber::new(config, node)?;
    subscriber
        .run(events)
        .await
        .context("Error occurred while running subscriber.")?;

    Ok(())
}
