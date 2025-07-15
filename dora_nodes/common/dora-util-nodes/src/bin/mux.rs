// Dora Mux Node
use dora_node_api::{dora_core::config::DataId, DoraNode, Event, Parameter};
use eyre::Result;
use robot_learning_rust::otel;
use tracing::{debug, info};

/// This node is used to multiplex multiple input streams into a single output stream "output"
/// 
/// Usage in dora graph:
/// 
/// ```yaml
/// - id: mux_node
///   custom:
///     build: cargo build -p dora-util-nodes -r
///     source: cargo run -r --bin dora-mux-node
///     inputs:
///       - input1
///       - input2
///       - input3
///     outputs:
///       - output
///     envs:
///       RUST_LOG: info
///       OTEL_EXPORTER_OTLP_ENDPOINT: http://localhost:4317
/// ```
fn main() -> Result<()> {
    let (mut node, mut events) = DoraNode::init_from_env()?;

    // setup tracing logger
    let subscriber = otel::get_subscriber(&node.id().to_string());
    let _log_subscriber = tracing::subscriber::set_default(subscriber);
    info!("Mux node started");

    while let Some(event) = events.recv() {
        match event {
            Event::Input {
                id,
                data,
                mut metadata,
            } => {
                debug!("Received input from stream: {}", id);
                metadata
                    .parameters
                    .insert("input_id".to_string(), Parameter::String(id.to_string()));
                node.send_output(
                    DataId::from("output".to_string()),
                    metadata.parameters,
                    data.0,
                )?;
                debug!("Forwarded input from {} to output", id);
            }
            Event::Stop | Event::InputClosed { id: _ } => {
                debug!("Received stop or all inputs closed. Exiting.");
                break;
            }
            _ => {
                // Ignore other events
            }
        }
    }
    info!("Mux node stopped.");
    Ok(())
}
