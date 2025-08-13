use anyhow::{Context, Result};
use dora_node_api::DoraNode;
use livekit_dora_bridge::{bridge::DoraLivekitBridge, config::BridgeConfig};
use robot_learning_rust::otel;
use tracing::info;

/// Entry point for the unified LiveKit bridge
///
/// This binary supports all three modes:
/// - Publisher only: publishes video/data from Dora to LiveKit
/// - Subscriber only: receives video/data from LiveKit to Dora
/// - Bidirectional: both publishes and subscribes simultaneously
///
/// # Environment Variables
/// - `LIVEKIT_BRIDGE_MODE`: "publisher", "subscriber", or "bidirectional" (default: "bidirectional")
/// - See `BridgeConfig::from_env()` for other required environment variables.
///
/// # Errors
/// Returns an error if:
/// - Configuration loading fails
/// - Dora node initialization fails (for subscriber modes)
/// - Bridge execution encounters errors
#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<()> {
    // Load and validate configuration
    let config = BridgeConfig::from_env().context("Failed to load configuration")?;
    config
        .validate()
        .context("Configuration validation failed")?;

    // Setup tracing logger with identity
    let subscriber = otel::get_subscriber(&config.identity);
    let _log_subscriber = tracing::subscriber::set_default(subscriber);

    #[cfg(feature = "trace")]
    otel::init_traces(&config.identity);

    #[cfg(feature = "metrics")]
    otel::init_metrics(&config.identity);

    info!("Starting unified LiveKit bridge with config: {:?}", config);

    // Initialize Dora node - always needed for event stream
    let (node, events) = DoraNode::init_from_env()
        .map_err(|e| anyhow::anyhow!("Could not initialize Dora node: {}", e))?;

    // Determine if we need the node for subscriber functionality
    let node_for_bridge = if config.bridge_mode.supports_subscriber() {
        Some(node)
    } else {
        None
    };

    // Wait a bit for initialization to complete
    tokio::time::sleep(std::time::Duration::from_secs(1)).await;

    // Create and run unified bridge
    let mut bridge =
        DoraLivekitBridge::new(config.clone(), config.bridge_mode.clone(), node_for_bridge)
            .context("Failed to create unified bridge")?;

    info!("Bridge initialized successfully, starting main loop...");

    bridge
        .run(events)
        .await
        .context("Error occurred while running unified bridge")?;

    info!("Unified LiveKit bridge shutdown complete");
    Ok(())
}
