use crate::{
    config::{BridgeConfig, BridgeMode},
    processors,
    utils::FpsTracker,
};
use anyhow::{Context, Result};
use dashmap::{DashMap, DashSet};
use dora_message::uhlc;
use dora_node_api::arrow::array::{
    Array, ArrayRef, Float64Array, Int64Array, StringArray, StructArray,
};
use dora_node_api::{
    dora_core::config::DataId, ArrowData, DoraNode, Event, EventStream, Metadata,
    MetadataParameters, Parameter,
};
use futures::StreamExt;
use livekit::options::VideoCodec;
use livekit::prelude::*;
use livekit::webrtc::prelude::*;
use livekit::webrtc::{
    video_frame::{I420Buffer, VideoFrame, VideoRotation},
    video_source::native::NativeVideoSource,
    video_stream::native::NativeVideoStream,
    video_track::RtcVideoTrack,
};
use livekit::{
    options::{TrackPublishOptions, VideoEncoding},
    DataPacket,
};
#[cfg(feature = "trace")]
use opentelemetry::global::{self, BoxedTracer};
#[cfg(feature = "metrics")]
use opentelemetry::metrics::{Counter, Meter};
#[cfg(feature = "trace")]
use opentelemetry::trace::{self, Span, TraceContextExt, Tracer};
#[cfg(any(feature = "trace", feature = "metrics"))]
use opentelemetry::{InstrumentationScope, KeyValue};
use robot_learning_rust::otel::metrics::NetworkMetricsReporter;
use rxing::common::HybridBinarizer;
use rxing::{
    BarcodeFormat, DecodeHints, Luma8LuminanceSource, MultiFormatReader, MultiFormatWriter, Writer,
};
use std::any::Any;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{broadcast, mpsc::UnboundedReceiver, Mutex, RwLock};
use tracing::{debug, error, info, warn};
use yuv::{
    rgb_to_yuv420, YuvChromaSubsampling, YuvConversionMode, YuvPlanarImageMut, YuvRange,
    YuvStandardMatrix,
};

/// Unified LiveKit bridge supporting both publisher and subscriber functionality
///
/// This bridge can operate in three modes:
/// - PublisherOnly: Publishes video frames and data from Dora topics to LiveKit rooms
/// - SubscriberOnly: Receives video/data from LiveKit and forwards to Dora
/// - Bidirectional: Both publishes and subscribes simultaneously
pub struct DoraLivekitBridge {
    // Core configuration
    config: BridgeConfig,
    bridge_mode: BridgeMode,

    // LiveKit connection
    room: Option<Room>,
    shutdown_tx: broadcast::Sender<()>,

    // Publisher components
    video_sources: Arc<DashMap<String, NativeVideoSource>>,
    publisher_attributes: Arc<DashMap<String, String>>,

    // Subscriber components
    node: Option<Arc<Mutex<DoraNode>>>,
    requested_outputs: Arc<DashSet<String>>,
    #[allow(dead_code)]
    processed_data: Arc<DashSet<String>>,
    current_owner: Arc<Mutex<Option<String>>>,
    last_activity: Arc<Mutex<Option<Instant>>>,
    lease_timeout: Duration,
    media_server_time: Arc<RwLock<Option<(u128, Instant)>>>,

    // Shared components
    fps_trackers: Arc<DashMap<String, FpsTracker>>,

    // Observability
    #[cfg(feature = "trace")]
    tracer: BoxedTracer,
    #[cfg(feature = "metrics")]
    meter: Meter,
    #[cfg(feature = "metrics")]
    meter_elements: Arc<DashMap<String, Box<dyn Any + Send + Sync>>>,
    #[cfg(feature = "metrics")]
    network_metrics_reporter: Option<NetworkMetricsReporter>,
}

impl DoraLivekitBridge {
    /// Create a new unified LiveKit bridge with the given configuration and mode
    ///
    /// # Arguments
    /// * `config` - Bridge configuration containing server details and credentials
    /// * `bridge_mode` - Operation mode (PublisherOnly, SubscriberOnly, or Bidirectional)
    /// * `node` - Optional Dora node (required for subscriber functionality)
    pub fn new(
        config: BridgeConfig,
        bridge_mode: BridgeMode,
        node: Option<DoraNode>,
    ) -> Result<Self> {
        let (shutdown_tx, _) = broadcast::channel(1);

        // Validate node requirement for subscriber modes
        if bridge_mode.supports_subscriber() && node.is_none() {
            return Err(anyhow::anyhow!(
                "Dora node is required for subscriber functionality"
            ));
        }

        let requested_outputs = if let Some(ref node) = node {
            Arc::new(Self::get_requested_outputs(node)?)
        } else {
            Arc::new(DashSet::new())
        };

        #[cfg(any(feature = "trace", feature = "metrics"))]
        let scope = InstrumentationScope::builder("unified_bridge")
            .with_attributes(vec![
                KeyValue::new("service.name", "livekit-dora-bridge-unified"),
                KeyValue::new("bridge.mode", format!("{bridge_mode:?}")),
            ])
            .build();

        Ok(Self {
            config,
            bridge_mode,
            room: None,
            shutdown_tx,
            video_sources: Arc::new(DashMap::new()),
            publisher_attributes: Arc::new(DashMap::new()),
            node: node.map(|n| Arc::new(Mutex::new(n))),
            requested_outputs,
            processed_data: Arc::new(DashSet::new()),
            current_owner: Arc::new(Mutex::new(None)),
            last_activity: Arc::new(Mutex::new(None)),
            lease_timeout: Duration::from_secs(30),
            media_server_time: Arc::new(RwLock::new(None)),
            fps_trackers: Arc::new(DashMap::new()),
            #[cfg(feature = "trace")]
            tracer: global::tracer_with_scope(scope.clone()),
            #[cfg(feature = "metrics")]
            meter: global::meter_with_scope(scope.clone()),
            #[cfg(feature = "metrics")]
            meter_elements: Arc::new(DashMap::new()),
            #[cfg(feature = "metrics")]
            network_metrics_reporter: None,
        })
    }

    /// Initialize components based on the bridge mode
    async fn init_components(&mut self) -> Result<()> {
        info!(
            "Initializing bridge components for mode: {:?}",
            self.bridge_mode
        );

        #[cfg(feature = "metrics")]
        if self.bridge_mode.supports_publisher() || self.bridge_mode.supports_subscriber() {
            self.init_meter_elements();
        }

        Ok(())
    }

    #[cfg(feature = "metrics")]
    fn init_meter_elements(&mut self) {
        // Publisher metrics
        if self.bridge_mode.supports_publisher() {
            self.meter_elements.insert(
                "video_frames_published".to_string(),
                Box::new(
                    self.meter
                        .u64_counter("video_frames_published")
                        .with_description("Number of video frames published by the bridge")
                        .build(),
                ),
            );

            self.meter_elements.insert(
                "data_packets_published".to_string(),
                Box::new(
                    self.meter
                        .u64_counter("data_packets_published")
                        .with_description("Number of data packets published by the bridge")
                        .build(),
                ),
            );
        }

        // Subscriber metrics
        if self.bridge_mode.supports_subscriber() {
            self.meter_elements.insert(
                "video_frames_received".to_string(),
                Box::new(
                    self.meter
                        .u64_counter("video_frames_received")
                        .with_description("Number of video frames received by the bridge")
                        .build(),
                ),
            );

            self.meter_elements.insert(
                "data_packets_received".to_string(),
                Box::new(
                    self.meter
                        .u64_counter("data_packets_received")
                        .with_description("Number of data packets received by the bridge")
                        .build(),
                ),
            );
        }

        // Common metrics
        self.meter_elements.insert(
            "events_handled".to_string(),
            Box::new(
                self.meter
                    .u64_counter("events_handled")
                    .with_description("Number of events handled by the bridge")
                    .build(),
            ),
        );

        // Start network metrics reporter
        self.network_metrics_reporter = Some(NetworkMetricsReporter::new(
            self.meter.clone(),
            Duration::from_secs(5),
        ));
    }

    /// Get the outputs of the node from the dataflow descriptor (for subscriber functionality)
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

    /// Get a reference to the connected room
    fn get_room(&self) -> Result<&Room> {
        self.room.as_ref().context("Room not connected")
    }

    /// Connect to the LiveKit room and start event handling
    pub async fn connect(&mut self) -> Result<UnboundedReceiver<RoomEvent>> {
        #[cfg(feature = "trace")]
        let mut span = self.tracer.start("livekit_connect");

        let token = self.config.generate_token().await?;
        let url = self.config.websocket_url();

        info!(
            "Connecting to LiveKit room: {} at {} (mode: {:?})",
            self.config.room_name, url, self.bridge_mode
        );

        let (room, room_events) = Room::connect(&url, &token, RoomOptions::default()).await?;

        info!("Successfully connected to room: {}", self.config.room_name);

        // Register RPC methods if subscriber functionality is enabled
        if self.bridge_mode.supports_subscriber() {
            Self::register_rpc_methods(&room, &self.current_owner, &self.last_activity);
        }

        self.room = Some(room);

        #[cfg(feature = "trace")]
        {
            span.set_attribute(KeyValue::new("room_name", self.config.room_name.clone()));
            span.set_attribute(KeyValue::new("url", url.clone()));
            span.set_attribute(KeyValue::new(
                "bridge_mode",
                format!("{:?}", self.bridge_mode),
            ));
            span.end();
        }

        Ok(room_events)
    }

    /// Handle incoming LiveKit room events based on bridge mode
    async fn handle_room_event(&self, event: RoomEvent) {
        match event {
            RoomEvent::Connected {
                participants_with_tracks,
            } => {
                info!("Room connected successfully (mode: {:?})", self.bridge_mode);
                if self.bridge_mode.supports_subscriber() {
                    debug!("Participants with tracks: {:?}", participants_with_tracks);
                    // Register RPC methods will be handled after room is connected
                    // The room is available from the event context
                }
            }
            RoomEvent::Disconnected { reason } => {
                warn!("Room disconnected: {:?}", reason);
            }
            RoomEvent::TrackSubscribed {
                track,
                publication: _,
                participant: _,
            } if self.bridge_mode.supports_subscriber() => match track {
                RemoteTrack::Video(video_track) => {
                    debug!("Video track discovered: {:?}", video_track);
                    if !self.requested_outputs.contains(&video_track.name())
                        && video_track.name() != "timestamp_us"
                    {
                        return;
                    }

                    let rtc_track = video_track.rtc_track();
                    let node = self.node.clone();
                    let fps_trackers = self.fps_trackers.clone();
                    let media_server_time = self.media_server_time.clone();

                    if let Some(node) = node {
                        tokio::spawn(async move {
                            if let Err(e) = Self::process_video_stream(
                                video_track.name(),
                                rtc_track,
                                node,
                                fps_trackers,
                                media_server_time,
                            )
                            .await
                            {
                                error!("Error processing video stream: {}", e);
                            }
                        });
                    }
                }
                RemoteTrack::Audio(audio_track) => {
                    debug!("Audio track discovered: {:?}", audio_track);
                }
            },
            RoomEvent::DataReceived {
                payload,
                topic,
                kind,
                participant,
            } if self.bridge_mode.supports_subscriber() => {
                debug!("Received data from participant: {:?}", participant);
                let topic = topic.unwrap_or("None".to_string());

                debug!(
                    "Received {} data for topic: {}",
                    match kind {
                        DataPacketKind::Reliable => "reliable",
                        DataPacketKind::Lossy => "lossy",
                    },
                    topic
                );

                if kind == DataPacketKind::Lossy && payload.len() > 1300 {
                    warn!("Payload is exceeding the recommended size of 1300 bytes for lossy data: {}", payload.len());
                }

                if let Some(ref node) = self.node {
                    if let Err(e) =
                        Self::process_received_data(&topic, &payload, node, &self.requested_outputs)
                            .await
                    {
                        error!("Error processing data for topic {}: {}", topic, e);
                    }
                }
            }
            _ => {
                // Handle other events or ignore based on mode
            }
        }
    }

    /// Register RPC methods for control management (subscriber functionality)
    fn register_rpc_methods(
        room: &Room,
        current_owner: &Arc<Mutex<Option<String>>>,
        last_activity: &Arc<Mutex<Option<Instant>>>,
    ) {
        info!("Attempting to register RPC methods...");

        // Clone the necessary data for the closures
        let current_owner_request = current_owner.clone();
        let last_activity_request = last_activity.clone();

        room.local_participant()
            .register_rpc_method("request_control".to_string(), move |data| {
                let current_owner = current_owner_request.clone();
                let last_activity = last_activity_request.clone();

                Box::pin(async move {
                    info!(
                        "RPC method 'request_control' called by: {}",
                        data.caller_identity
                    );
                    let mut owner_guard = current_owner.lock().await;
                    let mut activity_guard = last_activity.lock().await;

                    if owner_guard.is_none() {
                        *owner_guard = Some(data.caller_identity.to_string());
                        *activity_guard = Some(Instant::now());
                        info!("Control granted to: {}", data.caller_identity);
                        Ok("OK".to_string())
                    } else if owner_guard.as_ref().unwrap() == &data.caller_identity.to_string() {
                        *activity_guard = Some(Instant::now());
                        info!("Control renewed for: {}", data.caller_identity);
                        Ok("OK".to_string())
                    } else {
                        info!(
                            "Control request rejected for: {} (busy)",
                            data.caller_identity
                        );
                        return Ok(format!(
                            "BUSY. Current owner: {}",
                            owner_guard.as_ref().unwrap()
                        ));
                    }
                })
            });

        let current_owner_release = current_owner.clone();
        let last_activity_release = last_activity.clone();

        room.local_participant()
            .register_rpc_method("release_control".to_string(), move |data| {
                let current_owner = current_owner_release.clone();
                let last_activity = last_activity_release.clone();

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
            });

        info!("RPC methods 'request_control' and 'release_control' registered successfully");
    }

    /// Process received data from LiveKit (subscriber functionality)
    async fn process_received_data(
        topic: &str,
        payload: &[u8],
        node: &Arc<Mutex<DoraNode>>,
        requested_outputs: &Arc<DashSet<String>>,
    ) -> Result<()> {
        if !requested_outputs.contains(topic) {
            return Ok(());
        }

        let (data, timestamp) = if topic.starts_with("teleop") {
            let string_data = String::from_utf8_lossy(payload).to_string();
            (
                Arc::new(StringArray::from(vec![string_data])) as ArrayRef,
                None,
            )
        } else {
            processors::data::deserialize_dora_data(payload)
                .context("Failed to deserialize dora data")?
        };

        let mut parameters = MetadataParameters::default();
        if let Some(timestamp) = timestamp {
            parameters.insert(
                "timestamp_us".to_string(),
                Parameter::String(timestamp.to_duration().as_micros().to_string()),
            );
        }

        let mut node_guard = node.lock().await;
        debug!("Sending data to topic {}: {:?}", topic, &data);
        node_guard
            .send_output(DataId::from(topic.to_string()), parameters, data)
            .map_err(|e| anyhow::anyhow!("Failed to send output: {}", e))?;

        Ok(())
    }

    /// Process a video stream (subscriber functionality)
    async fn process_video_stream(
        topic: String,
        rtc_track: RtcVideoTrack,
        node: Arc<Mutex<DoraNode>>,
        fps_trackers: Arc<DashMap<String, FpsTracker>>,
        media_server_time: Arc<RwLock<Option<(u128, Instant)>>>,
    ) -> Result<()> {
        info!("Processing video stream for topic: {}", topic);
        fps_trackers.insert(topic.clone(), FpsTracker::new());

        let mut video_stream = NativeVideoStream::new(rtc_track);
        let data_id = DataId::from(topic.to_string());

        #[cfg(feature = "trace")]
        let tracer = global::tracer("livekit-dora-bridge-unified");

        while let Some(video_frame) = video_stream.next().await {
            #[cfg(feature = "trace")]
            let span = tracer
                .span_builder("process_video_stream")
                .with_attributes(vec![
                    KeyValue::new("video.topic", topic.to_string()),
                    KeyValue::new("video.timestamp_us.recv", video_frame.timestamp_us),
                    KeyValue::new("video.width", video_frame.buffer.width() as i64),
                    KeyValue::new("video.height", video_frame.buffer.height() as i64),
                ])
                .start(&tracer);
            #[cfg(feature = "trace")]
            let cx = opentelemetry::Context::current().with_span(span);

            debug!("received video frame from topic: {topic} - {video_frame:#?}");

            let width = video_frame.buffer.width();
            let height = video_frame.buffer.height();
            let mut data = vec![0u8; (width * height * 4) as usize];
            video_frame.buffer.to_argb(
                VideoFormatType::ABGR,
                &mut data,
                width * 4_u32,
                width as i32,
                height as i32,
            );

            if topic == "timestamp_us" {
                let data = data
                    .chunks_exact(4)
                    .map(|chunk| chunk[1])
                    .collect::<Vec<u8>>();
                let img =
                    image::ImageBuffer::<image::Luma<u8>, Vec<u8>>::from_raw(width, height, data)
                        .unwrap();

                let luma_source =
                    Luma8LuminanceSource::new(img.to_vec(), img.width(), img.height());
                let mut bitmap = rxing::BinaryBitmap::new(HybridBinarizer::new(luma_source));
                let mut reader = MultiFormatReader::default();
                let hints = DecodeHints {
                    TryHarder: Some(true),
                    ..Default::default()
                };
                reader.set_hints(&hints);
                let result = reader.decode_with_state(&mut bitmap);
                if let Ok(result) = result {
                    let timestamp_us = result.getText().parse::<u128>().unwrap();
                    media_server_time
                        .write()
                        .await
                        .replace((timestamp_us, Instant::now()));
                } else {
                    warn!("Failed to decode timestamp");
                }
            } else {
                let (data, mut meta_params) = {
                    #[cfg(feature = "trace")]
                    let _encode_span_guard = trace::mark_span_as_active(
                        tracer.start_with_context("encode_dora_image", &cx),
                    );

                    processors::image::encode_dora_image_rgb_from_rgba(
                        &data,
                        width as usize,
                        height as usize,
                        None,
                    )
                    .context("Failed to encode video frame to dora image")?
                };

                if let Some((server_time_us, client_time)) = *media_server_time.read().await {
                    let timestamp_us =
                        Instant::now().duration_since(client_time).as_micros() + server_time_us;
                    meta_params.insert(
                        "timestamp_us".to_string(),
                        Parameter::String(timestamp_us.to_string()),
                    );
                }

                let mut node_guard = node.lock().await;
                node_guard
                    .send_output(data_id.clone(), meta_params, data)
                    .map_err(|e| anyhow::anyhow!("Failed to send output: {}", e))?;

                if let Some(mut tracker) = fps_trackers.get_mut(&topic) {
                    tracker.update(&topic, "Receiving");
                }
            }

            #[cfg(feature = "trace")]
            cx.span().end();
        }

        Ok(())
    }

    /// Check control lease expiration (subscriber functionality)
    async fn check_control_lease(&self) {
        if !self.bridge_mode.supports_subscriber() {
            return;
        }

        let mut current_owner = self.current_owner.lock().await;
        let mut last_activity = self.last_activity.lock().await;

        if let (Some(_owner), Some(last)) = (current_owner.as_ref(), last_activity.as_ref()) {
            let elapsed = last.elapsed();
            info!(
                "Lease checker: owner={:?}, last_activity={:?}, elapsed={:?}",
                current_owner, last_activity, elapsed
            );
            if elapsed > self.lease_timeout {
                *current_owner = None;
                *last_activity = None;
                info!("Lease expired, released control");
            }
        }
    }

    /// Helper function to work with meter elements
    #[cfg(feature = "metrics")]
    fn with_meter_element<T: Any>(&mut self, name: &str, f: impl FnOnce(&mut T)) {
        if let Some(mut ref_mut) = self.meter_elements.get_mut(name) {
            if let Some(element) = ref_mut.downcast_mut::<T>() {
                f(element);
            }
        }
    }

    /// Main event loop for the unified bridge
    pub async fn run(&mut self, mut events: EventStream) -> Result<()> {
        info!(
            "Starting unified LiveKit bridge in mode: {:?}",
            self.bridge_mode
        );

        // Initialize components
        self.init_components().await?;

        // Connect to LiveKit
        let mut room_events = self.connect().await?;

        // Main event loop with mode-specific handling
        let mut shutdown_rx = self.shutdown_tx.subscribe();
        let mut lease_interval = tokio::time::interval(Duration::from_secs(5));

        loop {
            tokio::select! {
                // Handle Dora events (mainly for publisher functionality)
                Some(event) = events.recv_async() => {
                    match self.handle_dora_event(event).await {
                        Ok(should_continue) => {
                            if !should_continue {
                                break;
                            }
                        }
                        Err(e) => {
                            error!("Error handling Dora event: {}", e);
                        }
                    }
                },

                // Handle LiveKit events
                event = room_events.recv() => {
                    if let Some(event) = event {
                        self.handle_room_event(event).await;
                    } else {
                        warn!("Room events stream ended");
                        break;
                    }
                },

                // Control lease management (subscriber feature)
                _ = lease_interval.tick() => {
                    self.check_control_lease().await;
                },

                // Shutdown signal
                _ = shutdown_rx.recv() => {
                    info!("Shutting down unified bridge");
                    break;
                }
            }
        }

        info!("Shutting down unified LiveKit bridge");
        let _ = self.shutdown_tx.send(());
        Ok(())
    }

    /// Handle a single Dora event (mainly for publisher functionality)
    async fn handle_dora_event(&mut self, event: Event) -> Result<bool> {
        if !self.bridge_mode.supports_publisher() {
            // In subscriber-only mode, only handle stop events
            match event {
                Event::Input { id, .. } if id.as_str() == "stop" => {
                    info!("Received stop signal");
                    return Ok(false);
                }
                Event::Stop => {
                    info!("Received stop signal");
                    return Ok(false);
                }
                _ => return Ok(true),
            }
        }

        #[cfg(feature = "trace")]
        let _span_guard = trace::mark_span_as_active(
            self.tracer
                .span_builder("handle_dora_event")
                .start(&self.tracer),
        );

        match event {
            Event::Input { id, metadata, data } => {
                #[cfg(feature = "trace")]
                trace::get_active_span(|span| {
                    span.set_attributes(vec![
                        KeyValue::new("event.id", id.to_string()),
                        KeyValue::new("event.type", "input"),
                    ]);
                });
                self.handle_input_event(id, metadata, data).await
            }
            Event::InputClosed { id } => {
                info!("Input {} closed", id);
                Ok(true)
            }
            Event::Stop => {
                info!("Received stop signal");
                Ok(false)
            }
            _ => Ok(true),
        }
    }

    /// Handle input events (publisher functionality)
    async fn handle_input_event(
        &mut self,
        id: DataId,
        metadata: Metadata,
        data: ArrowData,
    ) -> Result<bool> {
        #[cfg(feature = "metrics")]
        self.with_meter_element::<Counter<u64>>("events_handled", |counter| {
            counter.add(
                1,
                &[
                    KeyValue::new("event.id", id.to_string()),
                    KeyValue::new("event.type", "input"),
                ],
            )
        });

        match id.as_str() {
            "stop" => {
                info!("Received stop signal");
                Ok(false)
            }
            "publisher_attributes" => {
                #[cfg(feature = "trace")]
                trace::get_active_span(|span| {
                    span.set_attribute(KeyValue::new("event.input.type", "attributes"));
                });
                self.process_publisher_attributes(data).await.map_err(|e| {
                    error!("Failed to process attributes for topic {}: {}", id, e);
                    e
                })?;
                Ok(true)
            }
            "tick" => {
                debug!("Publishing timestamp: {}", metadata.timestamp());
                self.publish_timestamp_qrcode(metadata).await?;
                Ok(true)
            }
            _ if self.is_video_topic(&id, &metadata) => {
                debug!("Processing image for topic: {}", id);
                self.process_dora_image(&id, metadata, data).await?;
                Ok(true)
            }
            _ if id.starts_with("data_") => {
                debug!("Processing data for topic: {}", id);
                self.process_dora_data(&id, metadata, data).await?;
                Ok(true)
            }
            _ if id.starts_with("file_") => {
                #[cfg(feature = "trace")]
                trace::get_active_span(|span| {
                    span.set_attribute(KeyValue::new("event.input.type", "file"));
                });
                // File processing not implemented yet
                Ok(true)
            }
            _ => {
                // Handle other topic types
                Ok(true)
            }
        }
    }

    /// Determine if a topic should be treated as video data
    fn is_video_topic(&self, id: &str, metadata: &Metadata) -> bool {
        if id.starts_with("video_") {
            return true;
        }

        if let Some(Parameter::String(data_type)) = metadata.parameters.get("data_type") {
            if data_type.starts_with("image/") {
                return true;
            }
        }

        false
    }

    /// Initialize a video source for a specific topic (publisher functionality)
    async fn try_init_video_source(&self, topic: &str, width: u32, height: u32) -> Result<()> {
        if !self.bridge_mode.supports_publisher() {
            return Ok(());
        }

        let room = self.get_room()?;

        if self.video_sources.contains_key(topic) {
            return Ok(()); // Already initialized
        }

        #[cfg(feature = "trace")]
        let _span_guard = trace::mark_span_as_active(
            self.tracer
                .span_builder("init_video_source")
                .with_attributes(vec![
                    KeyValue::new("source.topic", topic.to_string()),
                    KeyValue::new("source.width", width as i64),
                    KeyValue::new("source.height", height as i64),
                ])
                .start(&self.tracer),
        );

        info!(
            "Initializing video source for topic: {} ({}x{})",
            topic, width, height
        );

        let source = NativeVideoSource::new(VideoResolution { width, height });
        let track =
            LocalVideoTrack::create_video_track(topic, RtcVideoSource::Native(source.clone()));

        let options = TrackPublishOptions {
            source: TrackSource::Camera,
            simulcast: false,
            video_codec: VideoCodec::VP9,
            video_encoding: Some(VideoEncoding {
                max_bitrate: 3_000_000,
                max_framerate: self.config.fps as f64,
            }),
            stream: self.config.identity.clone(),
            ..Default::default()
        };

        let publication = room
            .local_participant()
            .publish_track(LocalTrack::Video(track), options)
            .await
            .context("Failed to publish video track")?;

        self.video_sources.insert(topic.to_string(), source);

        info!(
            "Successfully published track: {} with SID: {}",
            publication.name(),
            publication.sid()
        );

        // Initialize FPS tracker
        self.fps_trackers
            .insert(topic.to_string(), FpsTracker::new());

        Ok(())
    }

    /// Publish timestamp as QR code (publisher functionality)
    async fn publish_timestamp_qrcode(&self, metadata: Metadata) -> Result<()> {
        if !self.bridge_mode.supports_publisher() {
            return Ok(());
        }

        #[cfg(feature = "trace")]
        let _span_guard = trace::mark_span_as_active(
            self.tracer
                .span_builder("publish_timestamp_qrcode")
                .start(&self.tracer),
        );

        let current_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_micros()
            .to_string();

        let writer = MultiFormatWriter;
        let size = 20;
        let format = BarcodeFormat::QR_CODE;
        let matrix = writer
            .encode(&current_time, &format, size, size)
            .context("Failed to encode QR code")?;

        let qr_width = matrix.width();
        let qr_height = matrix.height();
        let mut image_data = vec![0; (qr_width * qr_height * 3) as usize];

        // Fill with white background
        for i in 0..(qr_width * qr_height) {
            image_data[i as usize * 3] = 255; // R
            image_data[i as usize * 3 + 1] = 255; // G
            image_data[i as usize * 3 + 2] = 255; // B
        }

        // Draw QR code
        for i in 0..qr_height {
            for j in 0..qr_width {
                if matrix.get(j, i) {
                    image_data[(i * qr_width + j) as usize * 3] = 0; // R
                    image_data[(i * qr_width + j) as usize * 3 + 1] = 0; // G
                    image_data[(i * qr_width + j) as usize * 3 + 2] = 0; // B
                }
            }
        }

        self.publish_video_frame(
            "timestamp_us",
            metadata.timestamp(),
            &image_data,
            qr_width,
            qr_height,
        )
        .await
        .context("Failed to publish video frame")?;

        Ok(())
    }

    /// Publish a video frame to LiveKit for a specific topic (publisher functionality)
    async fn publish_video_frame(
        &self,
        topic: &str,
        timestamp: uhlc::Timestamp,
        image_data: &[u8],
        width: u32,
        height: u32,
    ) -> Result<()> {
        if !self.bridge_mode.supports_publisher() {
            return Ok(());
        }

        #[cfg(feature = "trace")]
        let _span_guard = trace::mark_span_as_active(
            self.tracer
                .span_builder("publish_video_frame")
                .with_attributes(vec![
                    KeyValue::new("video.topic", topic.to_string()),
                    KeyValue::new("video.timestamp", timestamp.to_string()),
                    KeyValue::new(
                        "video.timestamp_us",
                        timestamp.get_time().to_duration().as_micros() as i64,
                    ),
                ])
                .start(&self.tracer),
        );

        // Initialize video source if needed
        self.try_init_video_source(topic, width, height).await?;

        let video_frame = self
            .prepare_video_frame(image_data, timestamp, width, height)
            .await
            .context("Failed to prepare video frame")?;

        debug!("timestamp_us: {}", video_frame.timestamp_us);

        let source = self
            .video_sources
            .get(topic)
            .context("Video source not found")?;

        // Capture the frame
        source.capture_frame(&video_frame);

        // Update FPS tracking
        if let Some(mut tracker) = self.fps_trackers.get_mut(topic) {
            tracker.update(topic, "Publishing");
        }

        Ok(())
    }

    /// Prepare a video frame from image data (publisher functionality)
    async fn prepare_video_frame(
        &self,
        image_data: &[u8],
        timestamp: uhlc::Timestamp,
        width: u32,
        height: u32,
    ) -> Result<VideoFrame<I420Buffer>> {
        #[cfg(feature = "trace")]
        let _span_guard = trace::mark_span_as_active(self.tracer.start("prepare_video_frame"));

        // Convert RGB to YUV420
        let mut planar_image =
            YuvPlanarImageMut::<u8>::alloc(width, height, YuvChromaSubsampling::Yuv420);
        rgb_to_yuv420(
            &mut planar_image,
            image_data,
            width * 3_u32,
            YuvRange::Full,
            YuvStandardMatrix::Bt601,
            YuvConversionMode::Balanced,
        )
        .context("Failed to convert RGB to YUV420")?;

        let y_plane_data = planar_image.y_plane.borrow().to_vec();
        let u_plane_data = planar_image.u_plane.borrow().to_vec();
        let v_plane_data = planar_image.v_plane.borrow().to_vec();

        let mut buffer = I420Buffer::new(width, height);
        let (y_plane, u_plane, v_plane) = buffer.data_mut();
        y_plane.copy_from_slice(&y_plane_data);
        u_plane.copy_from_slice(&u_plane_data);
        v_plane.copy_from_slice(&v_plane_data);

        Ok(VideoFrame {
            rotation: VideoRotation::VideoRotation0,
            timestamp_us: timestamp.get_time().to_duration().as_micros() as i64,
            buffer,
        })
    }

    /// Process Dora image data and publish to LiveKit (publisher functionality)
    async fn process_dora_image(
        &mut self,
        id: &str,
        metadata: Metadata,
        data: ArrowData,
    ) -> Result<()> {
        if !self.bridge_mode.supports_publisher() {
            return Ok(());
        }

        #[cfg(feature = "metrics")]
        self.with_meter_element::<Counter<u64>>("video_frames_published", |counter| {
            counter.add(1, &[KeyValue::new("topic", id.to_string())]);
        });

        #[cfg(feature = "trace")]
        let _span_guard = trace::mark_span_as_active(
            self.tracer
                .span_builder("process_dora_image")
                .with_attributes(vec![
                    KeyValue::new("image.topic", id.to_string()),
                    KeyValue::new("image.timestamp", metadata.timestamp().to_string()),
                ])
                .start(&self.tracer),
        );

        let (rgb_data, width, height) = {
            #[cfg(feature = "trace")]
            let _decode_span_guard =
                trace::mark_span_as_active(self.tracer.start("decode_dora_image"));

            processors::image::decode_dora_image(&metadata, data)
                .context("Failed to decode dora image")?
        };

        self.publish_video_frame(id, metadata.timestamp(), &rgb_data, width, height)
            .await
            .context("Failed to publish video frame")?;

        #[cfg(feature = "trace")]
        trace::get_active_span(|span| {
            span.set_attributes(vec![
                KeyValue::new("image.height", height as i64),
                KeyValue::new("image.width", width as i64),
            ]);
        });

        Ok(())
    }

    /// Process Dora data and publish to LiveKit (publisher functionality)
    async fn process_dora_data(
        &mut self,
        id: &str,
        metadata: Metadata,
        data: ArrowData,
    ) -> Result<()> {
        if !self.bridge_mode.supports_publisher() {
            return Ok(());
        }

        #[cfg(feature = "metrics")]
        self.with_meter_element::<Counter<u64>>("data_packets_published", |counter| {
            counter.add(1, &[KeyValue::new("topic", id.to_string())]);
        });

        #[cfg(feature = "trace")]
        let _span_guard = trace::mark_span_as_active(
            self.tracer
                .span_builder("process_dora_data")
                .with_attributes(vec![
                    KeyValue::new("data.type", data.data_type().to_string()),
                    KeyValue::new("data.length", data.len() as i64),
                    KeyValue::new("data.timestamp", metadata.timestamp().to_string()),
                ])
                .start(&self.tracer),
        );

        let payload = {
            #[cfg(feature = "trace")]
            let _serialize_span_guard = trace::mark_span_as_active(
                self.tracer
                    .span_builder("serialize_dora_data")
                    .start(&self.tracer),
            );

            processors::data::serialize_dora_data(data, &metadata.timestamp())
                .context("Failed to serialize dora data")?
        };

        let room = self.get_room()?;

        debug!("Sending data to topic {}: {} bytes", id, payload.len());

        if payload.len() > 10240 {
            warn!(
                "Data payload for topic {} exceeds 10KB limit: {} bytes, skip processing",
                id,
                payload.len()
            );
            return Ok(());
        }

        let reliable = payload.len() > 1024;
        room.local_participant()
            .publish_data(DataPacket {
                payload,
                topic: Some(id.to_string()),
                destination_identities: vec![],
                reliable,
            })
            .await
            .context("Failed to publish data")?;

        Ok(())
    }

    /// Process publisher attributes and set them as LiveKit participant attributes (publisher functionality)
    async fn process_publisher_attributes(&self, data: ArrowData) -> Result<()> {
        if !self.bridge_mode.supports_publisher() {
            return Ok(());
        }

        use anyhow::anyhow;

        // Try to downcast to StructArray
        let struct_array = data
            .as_any()
            .downcast_ref::<StructArray>()
            .ok_or_else(|| anyhow!("Expected ArrowData to be a StructArray for attributes"))?;

        for (i, field) in struct_array.fields().iter().enumerate() {
            let name = field.name();
            let raw_data: &ArrayRef = struct_array.column(i);
            if raw_data.len() > 1 || raw_data.is_empty() {
                return Err(anyhow!(
                    "Expected ArrowData to be a single string for attributes, current length: {}",
                    raw_data.len()
                ));
            }
            let value: String = match raw_data.data_type() {
                dora_message::arrow_schema::DataType::Utf8
                | dora_message::arrow_schema::DataType::LargeUtf8 => raw_data
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .ok_or_else(|| {
                        anyhow!("Expected ArrowData to be a StringArray for attributes")
                    })?
                    .value(0)
                    .to_string(),
                dora_message::arrow_schema::DataType::Int8
                | dora_message::arrow_schema::DataType::Int16
                | dora_message::arrow_schema::DataType::Int32
                | dora_message::arrow_schema::DataType::Int64 => raw_data
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| {
                        anyhow!("Expected ArrowData to be an Int64Array for attributes")
                    })?
                    .value(0)
                    .to_string(),
                dora_message::arrow_schema::DataType::Float16
                | dora_message::arrow_schema::DataType::Float32
                | dora_message::arrow_schema::DataType::Float64 => raw_data
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| {
                        anyhow!("Expected ArrowData to be a Float64Array for attributes")
                    })?
                    .value(0)
                    .to_string(),
                _ => {
                    return Err(anyhow!(
                        "Expected ArrowData to be a StringArray or Int64Array for attributes"
                    ));
                }
            };
            let old_value = self.publisher_attributes.insert(name.to_string(), value);
            if old_value.is_some() {
                info!(
                    "Overwriting existing attribute: {} = {}",
                    name,
                    old_value.unwrap()
                );
            }
        }

        info!("Setting attributes: {:?}", self.publisher_attributes);
        let room = self.get_room()?;
        let new_attributes = self
            .publisher_attributes
            .iter()
            .map(|r| (r.key().clone(), r.value().clone()))
            .collect();
        room.local_participant()
            .set_attributes(new_attributes)
            .await
            .context("Failed to set publisher attributes")?;
        Ok(())
    }
}
