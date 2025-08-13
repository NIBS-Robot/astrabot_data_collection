#!/bin/bash
# LiveKit Bridge Publisher Configuration Example
# Source this file or copy these exports to your environment

# Required: LiveKit API credentials
export LIVEKIT_API_KEY="your-api-key-here"
export LIVEKIT_API_SECRET="your-api-secret-here"

# Optional: Server configuration
export FPS=30
export LIVEKIT_SERVER_IP="192.168.10.13"
export LIVEKIT_SERVER_PORT="7880"
export LIVEKIT_TOKEN_PORT="5000"
export LIVEKIT_ROOM_NAME="my-room"
export LIVEKIT_IDENTITY="rust-publisher"

# Optional: Logging level
export RUST_LOG="info"

echo "LiveKit Bridge Publisher environment configured!"
echo "Usage: source config.example.sh"
echo "Then run: cargo run --release" 