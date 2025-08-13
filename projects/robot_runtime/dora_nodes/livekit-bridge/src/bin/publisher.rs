use anyhow::{Context, Result};
use dashmap::DashMap;
use dora_message::arrow_schema::DataType;
use dora_message::uhlc;
use dora_node_api::arrow::array::{Array, ArrayRef, Float64Array, Int64Array};
use dora_node_api::{
    dora_core::config::DataId, ArrowData, DoraNode, Event, EventStream, Metadata, Parameter,
};
use livekit::options::VideoCodec;
use livekit::prelude::*;
use livekit::webrtc::prelude::*;
use livekit::webrtc::{
    video_frame::{I420Buffer, VideoFrame, VideoRotation},
    video_source::native::NativeVideoSource,
};
use livekit::{
    options::{TrackPublishOptions, VideoEncoding},
    DataPacket,
};
use livekit_dora_bridge::{config::BridgeConfig, processors, utils::FpsTracker};
#[cfg(feature = "trace")]
use opentelemetry::global::{self, BoxedTracer};
#[cfg(feature = "metrics")]
use opentelemetry::metrics::Counter;
#[cfg(feature = "metrics")]
use opentelemetry::metrics::Meter;
use opentelemetry::trace::FutureExt;
#[cfg(feature = "trace")]
use opentelemetry::trace::{self, Span, Tracer};
#[cfg(any(feature = "trace", feature = "metrics"))]
use opentelemetry::{InstrumentationScope, KeyValue};
use robot_learning_rust::otel::{self, metrics::NetworkMetricsReporter};
use rxing::{BarcodeFormat, MultiFormatWriter, Writer};
use std::any::Any;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::broadcast;
use tracing::{debug, error, info, warn};
use yuv::{
    rgb_to_yuv420, YuvChromaSubsampling, YuvConversionMode, YuvPlanarImageMut, YuvRange,
    YuvStandardMatrix,
};

/// Main LiveKit bridge publisher
///
/// Handles the connection to LiveKit server, manages video sources,
/// and forwards video data from Dora to LiveKit rooms. Supports
/// multiple video topics with independent FPS tracking.
pub struct DoraLivekitPublisher {
    config: BridgeConfig,
    room: Option<Room>,
    video_sources: Arc<DashMap<String, NativeVideoSource>>,
    fps_trackers: Arc<DashMap<String, FpsTracker>>,
    shutdown_tx: broadcast::Sender<()>,
    publisher_attributes: Arc<DashMap<String, String>>,
    #[cfg(feature = "trace")]
    tracer: BoxedTracer,
    // TODO (CC): add some really useful metrics...
    #[cfg(feature = "metrics")]
    meter: Meter,
    #[cfg(feature = "metrics")]
    meter_elements: Arc<DashMap<String, Box<dyn Any + Send + Sync>>>,
    #[cfg(feature = "metrics")]
    #[allow(dead_code)]
    network_metrics_reporter: Option<NetworkMetricsReporter>,
}

impl DoraLivekitPublisher {
    /// Create a new LiveKit bridge with the given configuration
    ///
    /// # Arguments
    /// * `config` - Bridge configuration containing server details and credentials
    fn new(config: BridgeConfig) -> Self {
        let (shutdown_tx, _) = broadcast::channel(1);

        #[cfg(any(feature = "trace", feature = "metrics"))]
        let scope = InstrumentationScope::builder("publisher")
            .with_attributes(vec![KeyValue::new(
                "service.name",
                "livekit-dora-bridge-publisher",
            )])
            .build();

        Self {
            config,
            room: None,
            video_sources: Arc::new(DashMap::new()),
            fps_trackers: Arc::new(DashMap::new()),
            shutdown_tx,
            publisher_attributes: Arc::new(DashMap::new()),
            #[cfg(feature = "trace")]
            tracer: global::tracer_with_scope(scope.clone()),
            #[cfg(feature = "metrics")]
            meter: global::meter_with_scope(scope.clone()),
            #[cfg(feature = "metrics")]
            meter_elements: Arc::new(DashMap::new()),
            #[cfg(feature = "metrics")]
            network_metrics_reporter: None,
        }
    }

    #[cfg(feature = "metrics")]
    fn init_meter_elements(&mut self) {
        self.meter_elements.insert(
            "events_handled".to_string(),
            Box::new(
                self.meter
                    .u64_counter("handle_events")
                    .with_description("Number of events handled by the bridge")
                    .build(),
            ),
        );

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

        // Start network metrics reporter
        self.network_metrics_reporter = Some(NetworkMetricsReporter::new(
            self.meter.clone(),
            Duration::from_secs(5),
        ));
    }
    /// Get a reference to the connected room
    ///
    /// # Returns
    /// A reference to the room if connected
    ///
    /// # Errors
    /// Returns an error if the room is not connected
    fn get_room(&self) -> Result<&Room> {
        self.room.as_ref().context("Room not connected")
    }

    /// Connect to the LiveKit room and start event handling
    ///
    /// Establishes a WebSocket connection to the LiveKit server and spawns
    /// a background task to handle room events.
    ///
    /// # Errors
    /// Returns an error if connection fails or token generation fails
    pub async fn connect(&mut self) -> Result<()> {
        #[cfg(feature = "trace")]
        let mut span = self.tracer.start("livekit_connect");

        let token = self.config.generate_token().await?;
        let url = self.config.websocket_url();

        info!(
            "Connecting to LiveKit room: {} at {}",
            self.config.room_name, url
        );

        let (room, mut room_events) = Room::connect(&url, &token, RoomOptions::default()).await?;

        info!("Successfully connected to room: {}", self.config.room_name);

        // Handle room events
        let shutdown_rx = self.shutdown_tx.subscribe();
        tokio::spawn(async move {
            let mut shutdown_rx = shutdown_rx;
            loop {
                tokio::select! {
                    event = room_events.recv() => {
                        if let Some(event) = event {
                            Self::handle_room_event(event).await;
                        } else {
                            warn!("Room events stream ended");
                            break;
                        }
                    }
                    _ = shutdown_rx.recv() => {
                        info!("Shutting down room event handler");
                        break;
                    }
                }
            }
        });

        self.room = Some(room);

        #[cfg(feature = "trace")]
        {
            span.set_attribute(KeyValue::new("room_name", self.config.room_name.clone()));
            span.set_attribute(KeyValue::new("url", url.clone()));
            span.end();
        }

        Ok(())
    }

    /// Handle incoming LiveKit room events
    ///
    /// Processes various room events like participant connections, track subscriptions,
    /// and room state changes. Video tracks are automatically processed when subscribed.
    ///
    /// # Arguments
    /// * `event` - The room event to handle
    async fn handle_room_event(event: RoomEvent) {
        match event {
            RoomEvent::Connected { .. } => {
                info!("Room connected successfully");
            }
            RoomEvent::Disconnected { reason } => {
                warn!("Room disconnected: {:?}", reason);
            }
            _ => {
                // Handle other events as needed
            }
        }
    }

    /// Initialize a video source for a specific topic
    ///
    /// Creates a new video source and publishes it as a track in the LiveKit room.
    /// If the topic already has a video source, this is a no-op.
    ///
    /// # Arguments
    /// * `topic` - The topic name for the video source
    /// * `width` - Video frame width in pixels
    /// * `height` - Video frame height in pixels
    ///
    /// # Errors
    /// Returns an error if room is not connected or track publishing fails
    async fn try_init_video_source(&self, topic: &str, width: u32, height: u32) -> Result<()> {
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
            simulcast: false, // TODO: test open/close difference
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

    pub async fn publish_timestamp_qrcode(&self, metadata: Metadata) -> Result<()> {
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
        // Create a writer instance
        let writer = MultiFormatWriter;

        // Encode the data into a QR code BitMatrix
        let size = 20;
        let format = BarcodeFormat::QR_CODE;
        let matrix = writer
            .encode(&current_time, &format, size, size)
            .context("Failed to encode QR code")?;

        let qr_width = matrix.width();
        let qr_height = matrix.height();
        let mut image_data = vec![0; (qr_width * qr_height * 3) as usize];

        // Fill the entire image with white background (including border)
        for i in 0..(qr_width * qr_height) {
            image_data[i as usize * 3] = 255; // R
            image_data[i as usize * 3 + 1] = 255; // G
            image_data[i as usize * 3 + 2] = 255; // B
        }

        // Draw the QR code in the center
        for i in 0..qr_height {
            for j in 0..qr_width {
                if matrix.get(j, i) {
                    // Black pixels for QR code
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
        .with_current_context()
        .await
        .context("Failed to publish video frame")?;

        Ok(())
    }

    /// Publish a video frame to LiveKit for a specific topic
    ///
    /// Converts the provided image data to a LiveKit video frame and publishes it.
    /// Automatically initializes the video source if it doesn't exist yet.
    ///
    /// # Arguments
    /// * `topic` - The topic name for the video
    /// * `image_data` - Raw image data in RGB format
    /// * `width` - Image width in pixels
    /// * `height` - Image height in pixels
    ///
    /// # Errors
    /// Returns an error if video source initialization or frame capture fails
    pub async fn publish_video_frame(
        &self,
        topic: &str,
        timestamp: uhlc::Timestamp,
        image_data: &[u8],
        width: u32,
        height: u32,
    ) -> Result<()> {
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
        self.try_init_video_source(topic, width, height)
            .with_current_context()
            .await?;

        let video_frame = self
            .prepare_video_frame(image_data, timestamp, width, height)
            .with_current_context()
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

    /// Prepare a video frame from image data, converting from ARGB to YUV420
    ///
    /// # Arguments
    /// * `image_data` - Raw image data in RGB format
    /// * `width` - Image width in pixels
    /// * `height` - Image height in pixels
    ///
    /// # Returns
    /// Returns a `Result` containing the prepared `VideoFrame` or an error if conversion fails
    async fn prepare_video_frame(
        &self,
        image_data: &[u8],
        timestamp: uhlc::Timestamp,
        width: u32,
        height: u32,
    ) -> Result<VideoFrame<I420Buffer>> {
        #[cfg(feature = "trace")]
        let _span_guard = trace::mark_span_as_active(self.tracer.start("prepare_video_frame"));

        // Convert image data to LiveKit video frame
        // NOTE: livekit's helper functions are not working, so we need to do it with yuv crate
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

    /// Process Dora image data and publish to LiveKit
    ///
    /// Converts Dora's Arrow array format to LiveKit-compatible video frames.
    /// Currently uses placeholder dimensions and dummy data for testing.
    ///
    /// # Arguments
    /// * `topic` - The topic name for the image
    /// * `data` - Dora image data in Arrow array format
    ///
    /// # Errors
    /// Returns an error if image processing or publishing fails
    ///
    /// # Note
    /// This is a simplified implementation. A production version would need
    /// proper Arrow array parsing and image format conversion.
    async fn process_dora_image(
        &self,
        id: &str,
        metadata: Metadata,
        data: ArrowData,
    ) -> Result<()> {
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
            .with_current_context()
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

    /// Process Dora data and publish to LiveKit
    ///
    /// Serializes the Dora data and publishes it as a data packet.
    ///
    /// # Arguments
    /// * `id` - The topic name for the data
    /// * `metadata` - The metadata for the data
    /// * `data` - The data to publish
    ///
    /// # Errors
    /// Returns an error if data serialization or publishing fails
    async fn process_dora_data(&self, id: &str, metadata: Metadata, data: ArrowData) -> Result<()> {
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

        // NOTE: reliable, should we consider makeing it an option?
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

    async fn process_dora_file(
        &self,
        _id: &str,
        _metadata: Metadata,
        _data: ArrowData,
    ) -> Result<()> {
        #[cfg(feature = "trace")]
        let _span_guard = trace::mark_span_as_active(
            self.tracer
                .span_builder("process_dora_file")
                .start(&self.tracer),
        );

        Ok(())
    }

    /// Process publisher attributes and set them as LiveKit participant attributes
    ///
    /// Expects ArrowData to be a struct or record batch with "key" and "value" string columns.
    ///
    async fn process_publisher_attributes(&self, data: ArrowData) -> Result<()> {
        use anyhow::anyhow;
        use dora_node_api::arrow::array::{StringArray, StructArray};

        // Try to downcast to StructArray (if ArrowData is a struct)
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
                DataType::Utf8 | DataType::LargeUtf8 => raw_data
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .ok_or_else(|| {
                        anyhow!("Expected ArrowData to be a StringArray for attributes")
                    })?
                    .value(0)
                    .to_string(),
                DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => raw_data
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| {
                        anyhow!("Expected ArrowData to be an Int64Array for attributes")
                    })?
                    .value(0)
                    .to_string(),
                DataType::Float16 | DataType::Float32 | DataType::Float64 => raw_data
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

    /// Main event loop for processing Dora events
    ///
    /// Connects to LiveKit and processes incoming Dora events, forwarding
    /// video data to the LiveKit room and handling control signals.
    ///
    /// # Arguments
    /// * `node` - The Dora node instance
    /// * `events` - Stream of Dora events to process
    ///
    /// # Errors
    /// Returns an error if connection fails or event processing encounters issues
    pub async fn run(&mut self, mut events: EventStream) -> Result<()> {
        #[cfg(feature = "metrics")]
        self.init_meter_elements();

        info!("Starting LiveKit bridge publisher");

        // Connect to LiveKit
        self.connect().await?;

        // Main event loop
        while let Some(event) = events.recv_async().await {
            match self.handle_event(event).await {
                Ok(should_continue) => {
                    if !should_continue {
                        break;
                    }
                }
                Err(e) => {
                    error!("Error handling event: {}", e);
                    // Continue processing other events despite errors
                }
            }
        }

        info!("Shutting down LiveKit bridge publisher");
        let _ = self.shutdown_tx.send(());
        Ok(())
    }

    /// Handle a single Dora event
    ///
    /// # Arguments
    /// * `event` - The event to process
    ///
    /// # Returns
    /// Returns `Ok(true)` to continue processing, `Ok(false)` to stop, or `Err` on error
    async fn handle_event(&mut self, event: Event) -> Result<bool> {
        #[cfg(feature = "trace")]
        let _span_guard = trace::mark_span_as_active(
            self.tracer.span_builder("handle_event").start(&self.tracer),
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
                self.handle_input_event(id, metadata, data)
                    .with_current_context()
                    .await
            }
            Event::InputClosed { id } => {
                #[cfg(feature = "trace")]
                trace::get_active_span(|span| {
                    span.set_attributes(vec![
                        KeyValue::new("event.id", id.to_string()),
                        KeyValue::new("event.type", "input_closed"),
                    ]);
                });
                info!("Input {} closed", id);
                Ok(true)
            }
            Event::Stop => {
                #[cfg(feature = "trace")]
                trace::get_active_span(|span| {
                    span.set_attribute(KeyValue::new("event.type", "stop"));
                });
                info!("Received stop signal");
                Ok(false)
            }
            _ => Ok(true),
        }
    }

    /// Handle input events (data from Dora topics)
    ///
    /// # Arguments
    /// * `id` - Topic identifier
    /// * `metadata` - Topic metadata
    /// * `data` - Topic data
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

        #[cfg(feature = "trace")]
        let _span_guard = trace::mark_span_as_active(
            self.tracer
                .span_builder("handle_input_event")
                .with_attributes(vec![
                    KeyValue::new("event.id", id.to_string()),
                    KeyValue::new("event.metadata", format!("{metadata:?}")),
                ])
                .start(&self.tracer),
        );

        match id.as_str() {
            "stop" => {
                #[cfg(feature = "trace")]
                trace::get_active_span(|span| {
                    span.set_attribute(KeyValue::new("event.input.type", "stop"));
                });
                info!("Received stop signal");
                Ok(false)
            }
            "publisher_attributes" => {
                #[cfg(feature = "trace")]
                trace::get_active_span(|span| {
                    span.set_attribute(KeyValue::new("event.input.type", "attributes"));
                });
                self.process_publisher_attributes(data)
                    .with_current_context()
                    .await
                    .map_err(|e| {
                        error!("Failed to process attributes for topic {}: {}", id, e);
                        e
                    })?;
                Ok(true)
            }
            "tick" => {
                #[cfg(feature = "trace")]
                trace::get_active_span(|span| {
                    span.set_attribute(KeyValue::new("event.input.type", "tick"));
                    span.set_attribute(KeyValue::new(
                        "event.input.timestamp",
                        metadata.timestamp().to_string(),
                    ));
                });
                debug!("Publishing timestamp: {}", metadata.timestamp());
                self.publish_timestamp_qrcode(metadata)
                    .with_current_context()
                    .await
                    .map_err(|e| {
                        error!("Failed to publish timestamp QR code: {}", e);
                        e
                    })?;
                Ok(true)
            }
            _ if self.is_video_topic(&id, &metadata) => {
                #[cfg(feature = "metrics")]
                self.with_meter_element::<Counter<u64>>("video_frames_published", |counter| {
                    counter.add(1, &[KeyValue::new("topic", id.to_string())]);
                });

                #[cfg(feature = "trace")]
                trace::get_active_span(|span| {
                    span.set_attribute(KeyValue::new("event.input.type", "image"));
                });
                debug!("Processing image for topic: {}", id);

                self.process_dora_image(&id, metadata, data)
                    .with_current_context()
                    .await
                    .map_err(|e| {
                        error!("Failed to process image for topic {}: {}", id, e);
                        e
                    })?;
                Ok(true)
            }
            _ if id.starts_with("data_") => {
                #[cfg(feature = "metrics")]
                self.with_meter_element::<Counter<u64>>("data_packets_published", |counter| {
                    counter.add(1, &[KeyValue::new("topic", id.to_string())]);
                });

                #[cfg(feature = "trace")]
                trace::get_active_span(|span| {
                    span.set_attribute(KeyValue::new("event.input.type", "data"));
                });
                debug!("Processing data for topic: {}", id);

                self.process_dora_data(&id, metadata, data)
                    .with_current_context()
                    .await
                    .map_err(|e| {
                        error!("Failed to process data for topic {}: {}", id, e);
                        e
                    })?;
                Ok(true)
            }
            _ if id.starts_with("file_") => {
                #[cfg(feature = "trace")]
                trace::get_active_span(|span| {
                    span.set_attribute(KeyValue::new("event.input.type", "file"));
                });

                self.process_dora_file(&id, metadata, data)
                    .with_current_context()
                    .await
                    .map_err(|e| {
                        error!("Failed to process file for topic {}: {}", id, e);
                        e
                    })?;
                Ok(true)
            }
            _ => {
                // Handle other topic types here in the future
                Ok(true)
            }
        }
    }

    /// Determine if a topic should be treated as video data
    ///
    /// Checks both the topic ID patterns and metadata to identify video topics.
    /// Topics are considered video if:
    /// - Topic ID starts with "video_"
    /// - Metadata data_type starts with "image/"
    ///
    /// # Arguments
    /// * `id` - The topic identifier
    /// * `metadata` - Topic metadata containing type information
    ///
    /// # Returns
    /// `true` if the topic contains video/image data, `false` otherwise
    fn is_video_topic(&self, id: &str, metadata: &Metadata) -> bool {
        // Check topic ID patterns
        // TODO (CC): should be DEPRECATED!
        if id.starts_with("video_") {
            return true;
        }

        // Check metadata data_type
        if let Some(Parameter::String(data_type)) = metadata.parameters.get("data_type") {
            if data_type.starts_with("image/") {
                return true;
            }
        }

        false
    }

    /// Helper function to work with meter elements
    ///
    /// # Arguments
    /// * `name` - The name of the meter element
    /// * `f` - Closure to execute with the meter element
    #[cfg(feature = "metrics")]
    fn with_meter_element<T: Any>(&mut self, name: &str, f: impl FnOnce(&mut T)) {
        let mut ref_mut = self.meter_elements.get_mut(name).unwrap();
        let element = ref_mut.downcast_mut::<T>().unwrap();
        f(element);
    }
}

/// Entry point for the LiveKit bridge publisher
///
/// Initializes logging, loads configuration from environment variables,
/// creates a Dora node, and starts the main bridge event loop.
///
/// # Environment Variables
/// See `BridgeConfig::from_env()` for required environment variables.
///
/// # Errors
/// Returns an error if:
/// - Configuration loading fails
/// - Dora node initialization fails
/// - Bridge execution encounters errors
#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<()> {
    // DEPRECATION WARNING
    eprintln!("⚠️  DEPRECATION WARNING: This binary (livekit-bridge-publisher) is deprecated!");
    eprintln!("⚠️  Please use the unified binary instead: livekit-bridge-unified");
    eprintln!("⚠️  Set LIVEKIT_BRIDGE_MODE=publisher to get the same functionality.");
    eprintln!("⚠️  This binary will be removed in a future version.");
    eprintln!();

    let config: BridgeConfig = BridgeConfig::from_env().context("Failed to load configuration")?;

    // setup tracing logger
    let subscriber = otel::get_subscriber(&config.identity);
    let _log_subscriber = tracing::subscriber::set_default(subscriber);

    #[cfg(feature = "trace")]
    otel::init_traces(&config.identity);

    #[cfg(feature = "metrics")]
    otel::init_metrics(&config.identity);

    info!("Starting LiveKit Publisher with config: {:?}", config);

    // Initialize Dora node
    let (_, events) = DoraNode::init_from_env().expect("Could not init node.");

    // wait 1 sec for subscriber
    // TODO (CC): still required?
    tokio::time::sleep(std::time::Duration::from_secs(1)).await;

    // Create and run bridge
    let mut publisher: DoraLivekitPublisher = DoraLivekitPublisher::new(config);
    publisher
        .run(events)
        .await
        .expect("Error occurred while running bridge.");

    Ok(())
}
