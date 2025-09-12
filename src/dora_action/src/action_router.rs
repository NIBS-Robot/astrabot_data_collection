use anyhow::{Context, Result};
use dashmap::DashMap;
use dora_node_api::{
    dora_core::config::DataId, ArrowData, DoraNode, MetadataParameters, Parameter,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::{oneshot, Mutex};
use tracing::{debug, info, warn};
use uuid::Uuid;

/// Metadata for action communication matching the Python implementation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionMeta {
    pub action_type: ActionType,
    pub uuid: Uuid,
    pub caller_id: String,
    pub method_name: String,
    pub receiver_id: Option<String>,
    pub payload_type: String,
}

/// Type of action message
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ActionType {
    Request,
    Response,
}

/// Request message for action communication
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionRequest {
    #[serde(flatten)]
    pub meta: ActionMeta,
}

/// Response message for action communication
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionResponse {
    #[serde(flatten)]
    pub meta: ActionMeta,
    pub success: bool,
    pub error: String,
}

/// Action router service for handling action message routing and forwarding
pub struct ActionRouter {
    node: Arc<Mutex<DoraNode>>,
    /// Track routing information for action requests
    routing_table: DashMap<Uuid, String>,
    /// Track pending response for RPC action requests
    pending_table: DashMap<Uuid, oneshot::Sender<ArrowData>>,
    /// Track node connections for dynamic routing discovery
    pub known_nodes: HashMap<String, Vec<String>>, // method_name -> [node_ids]
}

impl ActionRouter {
    /// Create a new action router service
    pub fn new(node: Arc<Mutex<DoraNode>>) -> Result<Self> {
        Ok(Self {
            node,
            routing_table: DashMap::new(),
            pending_table: DashMap::new(),
            known_nodes: HashMap::new(),
        })
    }

    /// Handle action message (request or response)
    /// This is the main public API for processing action messages
    pub async fn handle_action_message(
        &self,
        port_id: &DataId,
        data: ArrowData,
        parameters: MetadataParameters,
    ) -> Result<()> {
        // Parse the port ID to extract node information
        // Expected format: "_action.<node_id>"
        let source_node_id = self.extract_node_id_from_port(port_id.as_str())?;

        debug!("Processing action message from node: {}", source_node_id);

        // Parse action metadata from parameters
        let action_meta = self.parse_action_metadata_from_parameters(&parameters)?;

        match action_meta.action_type {
            ActionType::Request => {
                self.handle_action_request(data, action_meta, parameters)
                    .await?;
            }
            ActionType::Response => {
                self.handle_action_response(data, action_meta, parameters)
                    .await?;
            }
        }

        Ok(())
    }

    /// Handle an action request by routing it to the appropriate receiver
    async fn handle_action_request(
        &self,
        data: ArrowData,
        action_meta: ActionMeta,
        parameters: MetadataParameters,
    ) -> Result<()> {
        debug!(
            "Handling action request: uuid={}, method={}, caller={}, receiver={:?}",
            action_meta.uuid,
            action_meta.method_name,
            action_meta.caller_id,
            action_meta.receiver_id
        );

        // Determine the receiver node
        let receiver_id = match &action_meta.receiver_id {
            Some(id) => id.clone(),
            None => {
                // Discover receiver based on method name
                self.discover_receiver_for_method(&action_meta.method_name)
                    .ok_or_else(|| {
                        anyhow::anyhow!("No receiver found for method: {}", action_meta.method_name)
                    })?
            }
        };

        // Store routing information for the response
        self.routing_table
            .insert(action_meta.uuid, action_meta.caller_id.clone());

        // Forward the request to the receiver
        let output_port = DataId::from(format!("_action.{receiver_id}"));

        debug!("Forwarding request to port: {}", output_port);

        let mut node_guard = self.node.lock().await;
        node_guard
            .send_output(output_port, parameters, &*data)
            .map_err(|e| anyhow::anyhow!("Failed to send action request to receiver: {}", e))?;

        info!(
            "Routed action request {} from {} to {} for method '{}'",
            action_meta.uuid, action_meta.caller_id, receiver_id, action_meta.method_name
        );

        Ok(())
    }

    /// Handle an action response by routing it back to the original caller
    async fn handle_action_response(
        &self,
        data: ArrowData,
        action_meta: ActionMeta,
        parameters: MetadataParameters,
    ) -> Result<()> {
        debug!(
            "Handling action response: uuid={}, caller={}",
            action_meta.uuid, action_meta.caller_id
        );

        // Check if this UUID is in the pending table
        if let Some((_, tx)) = self.pending_table.remove(&action_meta.uuid) {
            // Send data through oneshot channel
            if tx.is_closed() {
                warn!("action sender promise already fulfilled");
            } else {
                tx.send(data).map_err(|_| {
                    anyhow::anyhow!(
                        "Failed to send ArrowData for action response with uuid: {}",
                        action_meta.uuid
                    )
                })?;
            }
            return Ok(());
        }

        // Look up the original caller from our routing table
        let (_, caller_id) = self
            .routing_table
            .remove(&action_meta.uuid)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "No routing entry found for action response with uuid: {}",
                    action_meta.uuid
                )
            })?;

        // Forward the response back to the caller
        let output_port = DataId::from(format!("_action.{caller_id}"));

        debug!("Forwarding response to port: {}", output_port);

        let mut node_guard = self.node.lock().await;
        node_guard
            .send_output(output_port, parameters, &*data)
            .map_err(|e| anyhow::anyhow!("Failed to send action response to caller: {}", e))?;

        info!(
            "Routed action response {} back to caller {}",
            action_meta.uuid, caller_id
        );

        Ok(())
    }

    /// Extract node ID from action port name
    /// Expected format: "_action.<node_id>"
    fn extract_node_id_from_port(&self, port_id: &str) -> Result<String> {
        if let Some(node_id) = port_id.strip_prefix("_action.") {
            Ok(node_id.to_string())
        } else {
            Err(anyhow::anyhow!("Invalid action port format: {}", port_id))
        }
    }

    /// Parse action metadata from parameters
    fn parse_action_metadata_from_parameters(
        &self,
        parameters: &MetadataParameters,
    ) -> Result<ActionMeta> {
        let get_parameter = |name: &str| {
            parameters
                .get(name)
                .ok_or_else(|| anyhow::anyhow!("Missing {} in metadata", name))
        };

        Ok(ActionMeta {
            action_type: match get_parameter("action_type")? {
                Parameter::String(s) => match s.as_str() {
                    "REQUEST" => ActionType::Request,
                    "RESPONSE" => ActionType::Response,
                    _ => return Err(anyhow::anyhow!("Invalid action_type: {}", s)),
                },
                _ => return Err(anyhow::anyhow!("action_type must be a string")),
            },
            uuid: match get_parameter("uuid")? {
                Parameter::String(s) => Uuid::parse_str(s).context("Invalid UUID format")?,
                _ => return Err(anyhow::anyhow!("uuid must be a string")),
            },
            caller_id: match get_parameter("caller_id")? {
                Parameter::String(s) => s.clone(),
                _ => return Err(anyhow::anyhow!("caller_id must be a string")),
            },
            method_name: match get_parameter("method_name")? {
                Parameter::String(s) => s.clone(),
                _ => return Err(anyhow::anyhow!("method_name must be a string")),
            },
            receiver_id: match get_parameter("receiver_id")? {
                Parameter::String(s) => Some(s.clone()),
                _ => return Err(anyhow::anyhow!("receiver_id must be a string")),
            },
            payload_type: match get_parameter("payload_type")? {
                Parameter::String(s) => s.clone(),
                _ => return Err(anyhow::anyhow!("payload_type must be a string")),
            },
        })
    }

    /// Discover receiver node for a method (placeholder implementation)
    /// In a real implementation, this might query a service registry or use configuration
    pub fn discover_receiver_for_method(&self, method_name: &str) -> Option<String> {
        // For now, implement a simple discovery mechanism
        // This could be enhanced to use actual service discovery

        // TODO: Config file for node method mapping
        if let Some(nodes) = self.known_nodes.get(method_name) {
            if let Some(first_node) = nodes.first() {
                return Some(first_node.clone());
            }
        }
        None
        // Fallback: try to infer from method name or use configuration
        // For example, method "robot.move" might go to "robot_control_node"
        // let inferred_node = self.infer_node_from_method(method_name);

        // debug!(
        //     "Discovered receiver '{}' for method '{}'",
        //     inferred_node, method_name
        // );
        // Ok(inferred_node)
    }

    // /// Infer node ID from method name (simple heuristic)
    // fn infer_node_from_method(&self, method_name: &str) -> String {
    //     // Simple heuristic: extract service name from method
    //     if let Some(dot_index) = method_name.find('.') {
    //         let service_name = &method_name[..dot_index];
    //         format!("{service_name}_node")
    //     } else {
    //         // Fallback to a default pattern
    //         format!("{method_name}_node")
    //     }
    // }

    /// Register a node as capable of handling specific methods
    /// This could be called during node discovery or from configuration
    pub fn register_method_handler(&mut self, method_name: String, node_id: String) {
        self.known_nodes
            .entry(method_name)
            .or_default()
            .push(node_id);
    }

    /// Get receiver for a specific UUID to receive the action response
    pub fn get_receiver(&self, uuid: Uuid) -> oneshot::Receiver<ArrowData> {
        let (sender, receiver) = oneshot::channel();
        self.pending_table.insert(uuid, sender);
        receiver
    }
}
