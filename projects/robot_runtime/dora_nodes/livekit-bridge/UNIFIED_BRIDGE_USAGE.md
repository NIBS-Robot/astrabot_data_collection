# Unified LiveKit Bridge Usage Guide

## Overview

The unified LiveKit bridge (`livekit-bridge-unified`) consolidates the functionality of both publisher and subscriber into a single binary with three operation modes:

- **Publisher Only**: Publishes video/data from Dora to LiveKit
- **Subscriber Only**: Receives video/data from LiveKit to Dora
- **Bidirectional**: Both publishes and subscribes simultaneously (default)

## Quick Start

### 1. Basic Configuration

Set the required environment variables:

```bash
export LIVEKIT_ROOM_NAME="my-robot-room"
export LIVEKIT_IDENTITY="robot-bridge-001"
export LIVEKIT_SERVER_IP="192.168.10.13"  # Optional, defaults to 127.0.0.1
export LIVEKIT_SERVER_PORT="7880"         # Optional
export LIVEKIT_TOKEN_PORT="5000"          # Optional
```

### 2. Mode Selection

Choose your operation mode:

```bash
# Bidirectional mode (default) - both publish and subscribe
export LIVEKIT_BRIDGE_MODE="bidirectional"

# Publisher only - only publish to LiveKit
export LIVEKIT_BRIDGE_MODE="publisher"

# Subscriber only - only receive from LiveKit
export LIVEKIT_BRIDGE_MODE="subscriber"
```

### 3. Run the Bridge

```bash
cargo run --bin livekit-bridge-unified --release
```

## Configuration Options

### Core Settings

| Environment Variable | Description | Default | Required |
|---------------------|-------------|---------|----------|
| `LIVEKIT_ROOM_NAME` | LiveKit room name | - | ✅ |
| `LIVEKIT_IDENTITY` | Client identity | - | ✅ |
| `LIVEKIT_BRIDGE_MODE` | Operation mode | `bidirectional` | ❌ |
| `LIVEKIT_SERVER_IP` | LiveKit server IP | `127.0.0.1` | ❌ |
| `LIVEKIT_SERVER_PORT` | WebSocket port | `7880` | ❌ |
| `LIVEKIT_TOKEN_PORT` | Token server port | `5000` | ❌ |

### Advanced Settings

| Environment Variable | Description | Default | Required |
|---------------------|-------------|---------|----------|
| `FPS` | Video frame rate | `30` | ❌ |
| `LIVEKIT_LEASE_TIMEOUT` | Control lease timeout (seconds) | `30` | ❌ |
| `LIVEKIT_ENABLE_PUBLISHER` | Force enable publisher | Determined by mode | ❌ |
| `LIVEKIT_ENABLE_SUBSCRIBER` | Force enable subscriber | Determined by mode | ❌ |

## Usage Examples

### Example 1: Robot Video Streaming (Publisher Only)
**Dora Graph Configuration:**
```yaml
nodes:
  - id: livekit_publisher
    path: cargo run -r --bin livekit-bridge-unified
    inputs:
      video_image_left: camera/left
      video_image_right: camera/right
      data_sensors: sensors/combined
    env:
      LIVEKIT_BRIDGE_MODE: publisher
      LIVEKIT_ROOM_NAME: robot-streaming
      LIVEKIT_IDENTITY: robot-001
```

### Example 2: Remote Control (Subscriber Only)
**Dora Graph Configuration:**
```yaml
nodes:
  - id: livekit_subscriber
    path: cargo run -r --bin livekit-bridge-unified
    outputs:
      - teleop_commands
      - video_feed
    env:
      LIVEKIT_BRIDGE_MODE: subscriber
      LIVEKIT_ROOM_NAME: robot-control
      LIVEKIT_IDENTITY: robot-receiver-001
```

### Example 3: Full Bidirectional Communication

```bash
export LIVEKIT_BRIDGE_MODE="bidirectional"
export LIVEKIT_ROOM_NAME="robot-interaction"
export LIVEKIT_IDENTITY="robot-bridge-001"

cargo run --bin livekit-bridge-unified --release
```

**Dora Graph Configuration:**
```yaml
nodes:
  - id: livekit_bridge
    path: cargo run -r --bin livekit-bridge-unified
    inputs:
      video_image_left: camera/left
      video_image_right: camera/right
      data_sensors: sensors/all
      publisher_attributes: robot/attributes
      tick: timer/1s
    outputs:
      - teleop_commands
      - remote_video
      - control_data
    env:
      LIVEKIT_BRIDGE_MODE: bidirectional
      LIVEKIT_ROOM_NAME: robot-full-control
      LIVEKIT_IDENTITY: robot-001
```

## Topic Handling

### Publisher Topics (Input)

| Topic Pattern | Description | Example |
|---------------|-------------|---------|
| `video_*` | Video streams | `video_image_left`, `video_camera_main` |
| `data_*` | Data packets | `data_sensors`, `data_telemetry` |
| `publisher_attributes` | LiveKit participant attributes | Robot metadata |
| `tick` | Timestamp QR code generation | Timer events |
| `stop` | Shutdown signal | Graceful shutdown |

### Subscriber Topics (Output)

| Topic Pattern | Description | Example |
|---------------|-------------|---------|
| `teleop_*` | Teleoperation commands | `teleop_motion`, `teleop_camera` |
| Video tracks | Based on LiveKit track names | `video_stream_1`, `camera_feed` |
| Data tracks | Based on LiveKit data topics | `sensor_commands`, `control_input` |

### Metadata Support

The bridge preserves metadata including:
- **Timestamps**: Microsecond precision timing
- **Data Types**: `image/rgb8`, `image/rgba8`, etc.
- **Custom Parameters**: Application-specific metadata

## Control Management (Subscriber Mode)

The subscriber supports lease-based control for multi-client scenarios:

### RPC Methods

- **`request_control`**: Request exclusive control access
- **`release_control`**: Release current control lease

### Control Flow

1. Client calls `request_control` RPC method
2. If no current owner, control is granted
3. Owner must periodically renew by calling `request_control` again
4. Control expires after `LIVEKIT_LEASE_TIMEOUT` seconds of inactivity
5. Client calls `release_control` to explicitly release control

## Migration from Legacy Binaries

### From `livekit-bridge-publisher`

```bash
# Old way
cargo run --bin livekit-bridge-publisher

# New way
export LIVEKIT_BRIDGE_MODE="publisher"
cargo run --bin livekit-bridge-unified
```

### From `livekit-bridge-subscriber`

```bash
# Old way
cargo run --bin livekit-bridge-subscriber

# New way
export LIVEKIT_BRIDGE_MODE="subscriber"
cargo run --bin livekit-bridge-unified
```

### Deprecation Timeline

- **Current**: Legacy binaries show deprecation warnings but continue to work
- **Future**: Legacy binaries will be removed in a future version
- **Recommendation**: Migrate to unified bridge as soon as possible

## Troubleshooting

### Common Issues

1. **"Room not connected" errors**
   - Check network connectivity to LiveKit server
   - Verify server IP and port configuration
   - Ensure token server is accessible

2. **"Validation failed" errors**
   - Verify required environment variables are set
   - Check bridge mode configuration
   - Ensure consistent enable flags

3. **Video streaming issues**
   - Verify FPS settings match your hardware capabilities
   - Check image format compatibility
   - Monitor memory usage for large streams

4. **Control lease issues**
   - Increase `LIVEKIT_LEASE_TIMEOUT` for slower networks
   - Implement proper control release in client applications
   - Monitor RPC method calls for debugging

### Debug Logging

Enable detailed logging:

```bash
export RUST_LOG=debug
cargo run --bin livekit-bridge-unified --release
```

### Performance Monitoring

The bridge includes OpenTelemetry integration:

```bash
# Enable tracing
export RUST_LOG=info

# Enable metrics (if configured)
# Metrics will be available at configured endpoints
```

## Benefits of Unified Bridge

### Operational Benefits
- **Single Binary**: Easier deployment and maintenance
- **Shared Resources**: More efficient memory and network usage
- **Unified Configuration**: Single configuration file for all modes
- **Better Coordination**: Improved synchronization between pub/sub operations

### Performance Benefits
- **Connection Reuse**: Single LiveKit connection for bidirectional mode
- **Memory Efficiency**: Shared data structures and caches
- **Reduced Latency**: Direct data flow in bidirectional mode
- **Better Resource Management**: Unified lifecycle management

### Development Benefits
- **Code Reuse**: Shared components reduce duplication
- **Consistent Error Handling**: Unified error management
- **Simplified Testing**: Single test suite for all functionality
- **Better Maintainability**: Single codebase to maintain
