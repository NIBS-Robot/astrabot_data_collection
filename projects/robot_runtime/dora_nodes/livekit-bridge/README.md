# LiveKit Bridge Publisher (Rust)

A Rust implementation of the LiveKit bridge publisher for Dora, focusing on video forwarding functionality.

## Overview

This node receives video frames from Dora image topics and publishes them to a LiveKit room, enabling real-time video streaming for robotic applications.

## Features

- **Video Forwarding**: Publishes video frames from Dora topics to LiveKit rooms
- **FPS Tracking**: Monitors and logs publishing frame rates for each topic
- **Connection Management**: Robust connection handling with automatic retries
- **Async Processing**: Efficient async/await based implementation using Tokio
- **Environment Configuration**: Configurable via environment variables

## Dependencies

- **LiveKit Rust SDK**: Official LiveKit client for real-time communication
- **Dora Node API**: Integration with the Dora dataflow framework
- **Tokio**: Async runtime for concurrent operations
- **Image Processing**: Support for various image formats

## Configuration

Configure the bridge using environment variables:

### Required Variables

```bash
export LIVEKIT_API_KEY="your-api-key"
export LIVEKIT_API_SECRET="your-api-secret"
```

### Optional Variables

```bash
export FPS=30                           # Target FPS (default: 30)
export LIVEKIT_SERVER_IP=192.168.10.13  # LiveKit server IP
export LIVEKIT_SERVER_PORT=7880         # LiveKit server port
export LIVEKIT_TOKEN_PORT=5000          # Token server port
export LIVEKIT_ROOM_NAME=my-room        # Room name
export LIVEKIT_IDENTITY=rust-publisher  # Publisher identity
```

## Usage

### Building

```bash
cd robot_learning/dora_node/livekit-bridge
cargo build --release
```

### Running

```bash
# Set environment variables
export LIVEKIT_API_KEY="your-api-key"
export LIVEKIT_API_SECRET="your-api-secret"

# Run the bridge publisher
cargo run --release
```

### Dora Graph Configuration

Example YAML configuration for using in a Dora graph:

```yaml
nodes:
  - id: livekit_bridge_publisher
    path: cargo run -r --bin livekit-bridge-publisher
    inputs:
      video_image_left: stereo_camera/left
      video_image_right: stereo_camera/right
    env:
      FPS: 30
      LIVEKIT_SERVER_IP: 192.168.10.13
      LIVEKIT_SERVER_PORT: 7880
      LIVEKIT_ROOM_NAME: robot-streaming
      LIVEKIT_IDENTITY: robot-publisher
      LIVEKIT_API_KEY: your-api-key
      LIVEKIT_API_SECRET: your-api-secret
```

## Architecture

### Core Components

1. **BridgeConfig**: Environment-based configuration management
2. **LiveKitBridge**: Main bridge logic and LiveKit room management
3. **FpsTracker**: Per-topic frame rate monitoring
4. **Video Processing**: Dora to LiveKit image format conversion

### Key Features

- **Automatic Source Initialization**: Video sources are created dynamically when new topics are received
- **Error Handling**: Comprehensive error handling with context-aware messages  
- **Resource Management**: Proper cleanup of video sources and connections
- **Concurrent Processing**: Multiple video topics can be processed simultaneously

## Comparison with Python Implementation

The Rust implementation provides:

- **Better Performance**: Lower latency and higher throughput
- **Memory Safety**: Compile-time memory safety guarantees
- **Async Efficiency**: Native async/await support with Tokio
- **Type Safety**: Strong typing prevents common runtime errors
- **Resource Efficiency**: Lower memory usage and CPU overhead

## Current Limitations

- **Image Format Support**: Currently supports basic RGB/RGBA conversion
- **Dora Integration**: Simplified Arrow array processing (placeholder implementation)
- **Configuration**: Environment-only configuration (no config files yet)

## Future Enhancements

1. **Complete Dora Image Codec Integration**: Full support for Dora's image formats
2. **Dynamic Configuration**: Runtime configuration updates
3. **Multiple Room Support**: Publishing to multiple LiveKit rooms
4. **Advanced Video Processing**: Image filtering and transformation
5. **Metrics Export**: Prometheus metrics for monitoring
6. **Audio Support**: Extension to handle audio streams

## Troubleshooting

### Common Issues

1. **Connection Failures**: Check network connectivity and LiveKit server status
2. **Token Errors**: Verify API key and secret are correct
3. **Video Quality**: Adjust FPS and bitrate settings for your network
4. **Memory Usage**: Monitor memory consumption with large image streams

### Debugging

Enable debug logging:

```bash
export RUST_LOG=debug
cargo run --release
```

## Development

### Testing

```bash
# Run tests
cargo test

# Run with specific log level
RUST_LOG=info cargo run
```

### Code Structure

- `src/main.rs`: Main application entry point and bridge publisher implementation
- `Cargo.toml`: Dependencies and build configuration
- `README.md`: This documentation

## License

MIT License - see the main project license for details. 