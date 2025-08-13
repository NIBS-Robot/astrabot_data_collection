use anyhow::{Context, Result};
use std::env;
use std::time::Duration;

/// Operation mode for the LiveKit bridge
#[derive(Debug, Clone, PartialEq, Default)]
pub enum BridgeMode {
    /// Publisher only - publishes data to LiveKit
    PublisherOnly,
    /// Subscriber only - receives data from LiveKit
    SubscriberOnly,
    /// Bidirectional - both publishes and subscribes
    #[default]
    Bidirectional,
}

impl BridgeMode {
    /// Check if this mode supports publisher functionality
    pub fn supports_publisher(&self) -> bool {
        matches!(self, BridgeMode::PublisherOnly | BridgeMode::Bidirectional)
    }

    /// Check if this mode supports subscriber functionality
    pub fn supports_subscriber(&self) -> bool {
        matches!(self, BridgeMode::SubscriberOnly | BridgeMode::Bidirectional)
    }
}

impl std::str::FromStr for BridgeMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "publisher" | "publisher_only" => Ok(BridgeMode::PublisherOnly),
            "subscriber" | "subscriber_only" => Ok(BridgeMode::SubscriberOnly),
            "bidirectional" | "both" => Ok(BridgeMode::Bidirectional),
            _ => Err(anyhow::anyhow!(
                "Invalid bridge mode: {}. Valid options: publisher, subscriber, bidirectional",
                s
            )),
        }
    }
}

/// Configuration for the LiveKit bridge
///
/// Contains all necessary parameters for connecting to LiveKit server,
/// generating authentication tokens, and configuring video publishing/subscribing.
#[derive(Debug, Clone)]
pub struct BridgeConfig {
    pub fps: u32,
    pub server_ip: String,
    pub server_port: String,
    pub token_port: String,
    pub room_name: String,
    pub identity: String,

    // New fields for unified operation
    pub bridge_mode: BridgeMode,
    pub enable_publisher: bool,
    pub enable_subscriber: bool,
    pub lease_timeout: Duration,
}

impl BridgeConfig {
    /// Create a new BridgeConfig from environment variables
    ///
    /// # Environment Variables
    /// - `FPS`: Frame rate for video publishing (default: 30)
    /// - `LIVEKIT_SERVER_IP`: LiveKit server IP address (default: "127.0.0.1")
    /// - `LIVEKIT_SERVER_PORT`: LiveKit server WebSocket port (default: "7880")
    /// - `LIVEKIT_TOKEN_PORT`: Token server port (default: "5000")
    /// - `LIVEKIT_ROOM_NAME`: Room name to join (required)
    /// - `LIVEKIT_IDENTITY`: Client identity (required)
    /// - `LIVEKIT_BRIDGE_MODE`: Bridge operation mode - "publisher", "subscriber", or "bidirectional" (default: "bidirectional")
    /// - `LIVEKIT_ENABLE_PUBLISHER`: Enable publisher functionality (default: determined by mode)
    /// - `LIVEKIT_ENABLE_SUBSCRIBER`: Enable subscriber functionality (default: determined by mode)
    /// - `LIVEKIT_LEASE_TIMEOUT`: Control lease timeout in seconds for subscriber mode (default: 30)
    ///
    /// # Errors
    /// Returns an error if required environment variables are missing or invalid
    pub fn from_env() -> Result<Self> {
        let bridge_mode: BridgeMode = env::var("LIVEKIT_BRIDGE_MODE")
            .unwrap_or_else(|_| "bidirectional".to_string())
            .parse()
            .context("Invalid LIVEKIT_BRIDGE_MODE value")?;

        // Parse enable flags, defaulting based on bridge mode
        let enable_publisher = env::var("LIVEKIT_ENABLE_PUBLISHER")
            .map(|v| {
                v.parse::<bool>()
                    .unwrap_or(bridge_mode.supports_publisher())
            })
            .unwrap_or(bridge_mode.supports_publisher());

        let enable_subscriber = env::var("LIVEKIT_ENABLE_SUBSCRIBER")
            .map(|v| {
                v.parse::<bool>()
                    .unwrap_or(bridge_mode.supports_subscriber())
            })
            .unwrap_or(bridge_mode.supports_subscriber());

        let lease_timeout_secs = env::var("LIVEKIT_LEASE_TIMEOUT")
            .unwrap_or_else(|_| "30".to_string())
            .parse::<u64>()
            .context("Invalid LIVEKIT_LEASE_TIMEOUT value")?;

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
            bridge_mode,
            enable_publisher,
            enable_subscriber,
            lease_timeout: Duration::from_secs(lease_timeout_secs),
        })
    }

    /// Validate the configuration for consistency
    ///
    /// # Returns
    /// Ok(()) if configuration is valid, Err otherwise
    pub fn validate(&self) -> Result<()> {
        // Ensure at least one mode is enabled
        if !self.enable_publisher && !self.enable_subscriber {
            return Err(anyhow::anyhow!(
                "At least one of publisher or subscriber functionality must be enabled"
            ));
        }

        // Validate consistency between bridge mode and enable flags
        if self.bridge_mode.supports_publisher() && !self.enable_publisher {
            return Err(anyhow::anyhow!(
                "Bridge mode {:?} supports publisher but publisher is disabled",
                self.bridge_mode
            ));
        }

        if self.bridge_mode.supports_subscriber() && !self.enable_subscriber {
            return Err(anyhow::anyhow!(
                "Bridge mode {:?} supports subscriber but subscriber is disabled",
                self.bridge_mode
            ));
        }

        // Validate lease timeout for subscriber mode
        if self.enable_subscriber && self.lease_timeout.as_secs() == 0 {
            return Err(anyhow::anyhow!(
                "Lease timeout must be greater than 0 for subscriber functionality"
            ));
        }

        Ok(())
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
            bridge_mode: BridgeMode::Bidirectional,
            enable_publisher: true,
            enable_subscriber: true,
            lease_timeout: Duration::from_secs(30),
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

    #[test]
    fn test_bridge_mode_from_str() {
        assert_eq!(
            "publisher".parse::<BridgeMode>().unwrap(),
            BridgeMode::PublisherOnly
        );
        assert_eq!(
            "subscriber".parse::<BridgeMode>().unwrap(),
            BridgeMode::SubscriberOnly
        );
        assert_eq!(
            "bidirectional".parse::<BridgeMode>().unwrap(),
            BridgeMode::Bidirectional
        );
        assert!("invalid".parse::<BridgeMode>().is_err());
    }

    #[test]
    fn test_bridge_mode_supports() {
        let publisher_mode = BridgeMode::PublisherOnly;
        assert!(publisher_mode.supports_publisher());
        assert!(!publisher_mode.supports_subscriber());

        let subscriber_mode = BridgeMode::SubscriberOnly;
        assert!(!subscriber_mode.supports_publisher());
        assert!(subscriber_mode.supports_subscriber());

        let bidirectional_mode = BridgeMode::Bidirectional;
        assert!(bidirectional_mode.supports_publisher());
        assert!(bidirectional_mode.supports_subscriber());
    }

    #[test]
    fn test_config_validation() {
        let valid_config = new_test();
        assert!(valid_config.validate().is_ok());

        // Test invalid config - both disabled
        let mut invalid_config = new_test();
        invalid_config.enable_publisher = false;
        invalid_config.enable_subscriber = false;
        assert!(invalid_config.validate().is_err());

        // Test invalid config - zero lease timeout with subscriber enabled
        let mut invalid_config = new_test();
        invalid_config.lease_timeout = Duration::from_secs(0);
        assert!(invalid_config.validate().is_err());
    }
}
