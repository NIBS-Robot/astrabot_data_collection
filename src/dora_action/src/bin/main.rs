use anyhow::{Context, Result};
use dora_action::action_router::ActionRouter;
use dora_node_api::{DoraNode, Event};
use futures::StreamExt;
use robot_learning_rust::otel;
use std::sync::Arc;
use tokio::sync::Mutex;
use tracing::{debug, error, info, warn};

/// Entry point for the Dora action router
///
/// This binary serves as a router/forwarder for action messages between Dora nodes.
/// It receives action requests/responses and forwards them to appropriate destinations.
///
/// Node definition:
/// - inputs: "_action.<node_id>" - action message input port connected from <node_id>/_action_out
/// - outputs: "_action.<node_id>" - action output port that should be connected to <node_id>/_action_in
///
/// # Errors
/// Returns an error if:
/// - Dora node initialization fails
/// - Action router execution encounters errors
#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<()> {
    // Setup tracing logger
    let service_name = "dora-action-router";
    let subscriber = otel::get_subscriber(service_name);
    let _log_subscriber = tracing::subscriber::set_default(subscriber);

    #[cfg(feature = "trace")]
    otel::init_traces(service_name);

    #[cfg(feature = "metrics")]
    otel::init_metrics(service_name);

    info!("Starting Dora action router");

    // Initialize Dora node
    let (node, mut events) = DoraNode::init_from_env()
        .map_err(|e| anyhow::anyhow!("Could not initialize Dora node: {}", e))?;

    info!("Dora node initialized successfully");

    // Create action router
    let node_arc = Arc::new(Mutex::new(node));
    let mut router =
        ActionRouter::new(node_arc.clone()).context("Failed to create action router")?;

    info!("Action router initialized, starting main loop...");

    // Main event loop
    while let Some(event) = events.next().await {
        if let Err(e) = handle_event(&mut router, event).await {
            error!("Error handling event: {}", e);
            // Continue processing other events instead of crashing
        }
    }

    info!("Dora action router shutdown complete");
    Ok(())
}

/// Handle a single event from the Dora node
async fn handle_event(router: &mut ActionRouter, event: Event) -> Result<()> {
    match event {
        Event::Input { id, data, metadata } => {
            debug!("Received input event: id={}, metadata={:?}", id, metadata);

            // Check if this is an action message (starts with "_action")
            if id.as_str().starts_with("_action") {
                router
                    .handle_action_message(&id, data, metadata.parameters)
                    .await?;
            } else {
                debug!("Ignoring non-action input: {}", id);
            }
        }
        Event::Stop => {
            info!("Received stop signal, shutting down action router");
            return Ok(());
        }
        Event::InputClosed { id } => {
            debug!("Input closed: {}", id);
        }
        Event::Error(error) => {
            warn!("Received error event: {}", error);
        }
        _ => {
            debug!("Received unhandled event: {:?}", event);
        }
    }
    Ok(())
}
