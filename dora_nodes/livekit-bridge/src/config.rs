use anyhow::{Context, Result};
use std::env;

/// Configuration for the LiveKit bridge
///
/// Contains all necessary parameters for connecting to LiveKit server,
/// generating authentication tokens, and configuring video publishing.
#[derive(Debug, Clone)]
pub struct BridgeConfig {
    pub fps: u32,
    pub server_ip: String,
    pub server_port: String,
    pub token_port: String,
    pub room_name: String,
    pub identity: String,
}

impl BridgeConfig {
    /// Create a new BridgeConfig from environment variables
    ///
    /// # Environment Variables
    /// - `FPS`: Frame rate for video publishing (default: 30)
    /// - `LIVEKIT_SERVER_IP`: LiveKit server IP address (default: "192.168.10.13")
    /// - `LIVEKIT_SERVER_PORT`: LiveKit server WebSocket port (default: "7880")
    /// - `LIVEKIT_TOKEN_PORT`: Token server port (default: "5000")
    /// - `LIVEKIT_ROOM_NAME`: Room name to join (required)
    /// - `LIVEKIT_IDENTITY`: Client identity (required)
    ///
    /// # Errors
    /// Returns an error if required environment variables are missing or invalid
    pub fn from_env() -> Result<Self> {
        Ok(Self {
            fps: env::var("FPS")
                .unwrap_or_else(|_| "30".to_string())
                .parse()
                .context("Invalid FPS value")?,
            server_ip: env::var("LIVEKIT_SERVER_IP").unwrap_or("127.0.0.1".to_string()),
            server_port: env::var("LIVEKIT_SERVER_PORT").unwrap_or("7880".to_string()),
            token_port: env::var("LIVEKIT_TOKEN_PORT").unwrap_or("5000".to_string()),
            room_name: env::var("LIVEKIT_ROOM_NAME").context("LIVEKIT_ROOM_NAME must be set")?,
            identity: env::var("LIVEKIT_IDENTITY").context("LIVEKIT_IDENTITY must be set")?,
        })
    }

    /// Get the WebSocket URL for connecting to LiveKit server
    pub fn websocket_url(&self) -> String {
        format!("ws://{}:{}", self.server_ip, self.server_port)
    }

    /// Get the HTTP URL for token generation
    pub fn token_url(&self) -> String {
        format!("http://{}:{}/token", self.server_ip, self.token_port)
    }

    /// Generate a JWT access token for LiveKit authentication
    ///
    /// Makes a POST request to the token server endpoint with the required
    /// identity and room information.
    ///
    /// # Returns
    /// A JWT token string that can be used to connect to the LiveKit room
    ///
    /// # Errors
    /// Returns an error if token generation fails
    pub async fn generate_token(&self) -> Result<String> {
        let token_url = self.token_url();

        let client = reqwest::Client::new();
        let response = client
            .post(&token_url)
            .json(&serde_json::json!({
                "identity": self.identity,
                "name": self.identity,
                "ttl": 12,
                "room": self.room_name
            }))
            .send()
            .await
            .context("Failed to send token request")?;

        if response.status().is_success() {
            let json_response: serde_json::Value = response
                .json()
                .await
                .context("Failed to parse token response")?;

            json_response["token"]
                .as_str()
                .map(|s| s.to_string())
                .ok_or_else(|| anyhow::anyhow!("Token not found in response"))
        } else {
            let status = response.status();
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            Err(anyhow::anyhow!(
                "Failed to get token: HTTP {} - {}",
                status,
                error_text
            ))
        }
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    /// Create a new BridgeConfig with default test values
    fn new_test() -> BridgeConfig {
        BridgeConfig {
            fps: 30,
            server_ip: "test.livekit.io".to_string(),
            server_port: "7880".to_string(),
            token_port: "5000".to_string(),
            room_name: "test_room".to_string(),
            identity: "test_participant".to_string(),
        }
    }

    #[test]
    fn test_bridge_config_creation() {
        let config = new_test();

        assert_eq!(config.fps, 30);
        assert_eq!(config.server_ip, "test.livekit.io");
        assert_eq!(config.server_port, "7880");
        assert_eq!(config.token_port, "5000");
        assert_eq!(config.room_name, "test_room");
        assert_eq!(config.identity, "test_participant");
    }

    #[test]
    fn test_bridge_config_websocket_url() {
        let config = new_test();
        let url = config.websocket_url();

        assert_eq!(url, "ws://test.livekit.io:7880");
    }
}
