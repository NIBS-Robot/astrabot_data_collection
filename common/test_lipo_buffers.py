#!/usr/bin/env python3
"""
Test script for LiPo buffer classes
"""

import numpy as np
import time
from robot_policy_deploy.common.action_stamped_buffer import SingleActionLiPoBuffer, DualActionLiPoBuffer

def test_single_action_lipo_buffer():
    """Test SingleActionLiPoBuffer"""
    print("=== Testing SingleActionLiPoBuffer ===")
    
    # Initialize buffer
    buffer = SingleActionLiPoBuffer(
        sample_fps=15.0,
        control_fps=200.0,
        replan_threshold=10,
        action_exec_offset=0,
        interpolate_safe_redundancy=5,
        chunk_size=50,
        blending_horizon=10,
        action_dim=7,
        len_time_delay=3,
        dt=0.0333,
        epsilon_blending=0.02,
        epsilon_path=0.003,
        solver="CLARABEL"
    )
    
    # Generate test actions
    action_length = 20
    action_dim = 7
    
    # Create smooth test actions
    t = np.linspace(0, 2*np.pi, action_length)
    actions = np.zeros((action_length, action_dim))
    for i in range(action_dim):
        actions[:, i] = np.sin(t + i * 0.5) * 0.5 + np.random.normal(0, 0.01, action_length)
    
    print(f"Generated test actions shape: {actions.shape}")
    print(f"Action range: [{actions.min():.3f}, {actions.max():.3f}]")
    
    # Test update_action
    print("\nTesting update_action...")
    buffer.update_action(actions)
    
    # Wait for processing
    time.sleep(0.1)
    
    # Test pop
    print("Testing pop...")
    popped_actions = []
    while True:
        action = buffer.pop()
        if action is None:
            break
        popped_actions.append(action)
    
    if popped_actions:
        popped_actions = np.array(popped_actions)
        print(f"Popped {len(popped_actions)} actions, shape: {popped_actions.shape}")
        print(f"Popped action range: [{popped_actions.min():.3f}, {popped_actions.max():.3f}]")
    else:
        print("No actions popped")
    
    # Test replanning_needed
    print(f"Replanning needed: {buffer.replanning_needed}")
    
    # Test LiPo logs
    print("\nLiPo optimization statistics:")
    buffer.print_lipo_times()
    
    # Test reset
    print("\nTesting reset...")
    buffer.reset()
    print(f"After reset - Replanning needed: {buffer.replanning_needed}")
    
    print("SingleActionLiPoBuffer test completed!\n")

def test_dual_action_lipo_buffer():
    """Test DualActionLiPoBuffer"""
    print("=== Testing DualActionLiPoBuffer ===")
    
    # Initialize buffer
    buffer = DualActionLiPoBuffer(
        sample_fps=15.0,
        control_fps=200.0,
        replan_threshold=10,
        action_exec_offset=0,
        interpolate_safe_redundancy=5,
        chunk_size=50,
        blending_horizon=10,
        action_dim=7,  # Per arm
        len_time_delay=3,
        dt=0.0333,
        epsilon_blending=0.02,
        epsilon_path=0.003,
        solver="CLARABEL"
    )
    
    # Generate test actions for dual arms
    action_length = 20
    action_dim_total = 14  # 7 for left arm + 7 for right arm
    
    # Create smooth test actions
    t = np.linspace(0, 2*np.pi, action_length)
    actions = np.zeros((action_length, action_dim_total))
    for i in range(action_dim_total):
        actions[:, i] = np.sin(t + i * 0.5) * 0.5 + np.random.normal(0, 0.01, action_length)
    
    print(f"Generated test actions shape: {actions.shape}")
    print(f"Action range: [{actions.min():.3f}, {actions.max():.3f}]")
    
    # Test update_action
    print("\nTesting update_action...")
    buffer.update_action(actions)
    
    # Wait for processing
    time.sleep(0.1)
    
    # Test pop
    print("Testing pop...")
    popped_actions = []
    while True:
        action = buffer.pop()
        if action is None:
            break
        popped_actions.append(action)
    
    if popped_actions:
        popped_actions = np.array(popped_actions)
        print(f"Popped {len(popped_actions)} actions, shape: {popped_actions.shape}")
        print(f"Popped action range: [{popped_actions.min():.3f}, {popped_actions.max():.3f}]")
    else:
        print("No actions popped")
    
    # Test replanning_needed
    print(f"Replanning needed: {buffer.replanning_needed}")
    
    # Test LiPo logs
    print("\nLiPo optimization statistics:")
    buffer.print_lipo_times()
    
    # Test reset
    print("\nTesting reset...")
    buffer.reset()
    print(f"After reset - Replanning needed: {buffer.replanning_needed}")
    
    print("DualActionLiPoBuffer test completed!\n")

def test_continuous_updates():
    """Test continuous updates to simulate real usage"""
    print("=== Testing Continuous Updates ===")
    
    buffer = SingleActionLiPoBuffer(
        sample_fps=15.0,
        control_fps=200.0,
        replan_threshold=5,
        chunk_size=30,
        blending_horizon=8,
        action_dim=7,
        len_time_delay=2,
        dt=0.0333,
        epsilon_blending=0.02,
        epsilon_path=0.003,
        solver="CLARABEL"
    )
    
    # Simulate continuous action updates
    for i in range(5):
        print(f"\n--- Update {i+1} ---")
        
        # Generate new actions
        action_length = 15
        action_dim = 7
        t = np.linspace(0, 2*np.pi, action_length)
        actions = np.zeros((action_length, action_dim))
        for j in range(action_dim):
            actions[:, j] = np.sin(t + j * 0.5 + i * 0.3) * 0.5 + np.random.normal(0, 0.01, action_length)
        
        print(f"Generated actions shape: {actions.shape}")
        
        # Update buffer
        buffer.update_action(actions)
        
        # Wait for processing
        time.sleep(0.05)
        
        # Pop some actions
        popped_count = 0
        while popped_count < 10:
            action = buffer.pop()
            if action is None:
                break
            popped_count += 1
        
        print(f"Popped {popped_count} actions")
        print(f"Replanning needed: {buffer.replanning_needed}")
    
    # Final statistics
    print("\nFinal LiPo statistics:")
    buffer.print_lipo_times()
    
    print("Continuous updates test completed!")

def test_blending_effect():
    """Test the blending effect of LiPo optimization"""
    print("=== Testing Blending Effect ===")
    
    buffer = SingleActionLiPoBuffer(
        sample_fps=15.0,
        control_fps=200.0,
        replan_threshold=5,
        chunk_size=40,
        blending_horizon=10,
        action_dim=7,
        len_time_delay=2,
        dt=0.0333,
        epsilon_blending=0.02,
        epsilon_path=0.003,
        solver="CLARABEL"
    )
    
    # Generate different action patterns to test blending
    action_length = 25
    action_dim = 7
    
    for i in range(3):
        print(f"\n--- Blending Test {i+1} ---")
        
        # Create different action patterns
        if i == 0:
            # Sine wave pattern
            t = np.linspace(0, 2*np.pi, action_length)
            actions = np.zeros((action_length, action_dim))
            for j in range(action_dim):
                actions[:, j] = np.sin(t + j * 0.5) * 0.5
        elif i == 1:
            # Linear pattern
            actions = np.zeros((action_length, action_dim))
            for j in range(action_dim):
                actions[:, j] = np.linspace(0, 1, action_length) + j * 0.1
        else:
            # Random pattern
            actions = np.random.normal(0, 0.3, (action_length, action_dim))
        
        print(f"Generated actions shape: {actions.shape}")
        print(f"Action range: [{actions.min():.3f}, {actions.max():.3f}]")
        
        # Update buffer
        buffer.update_action(actions)
        
        # Wait for processing
        time.sleep(0.05)
        
        # Pop some actions
        popped_count = 0
        while popped_count < 15:
            action = buffer.pop()
            if action is None:
                break
            popped_count += 1
        
        print(f"Popped {popped_count} actions")
        print(f"Replanning needed: {buffer.replanning_needed}")
    
    # Final statistics
    print("\nFinal LiPo statistics:")
    buffer.print_lipo_times()
    
    print("Blending effect test completed!")

if __name__ == "__main__":
    print("Starting LiPo Buffer Tests...\n")
    
    try:
        test_single_action_lipo_buffer()
        test_dual_action_lipo_buffer()
        test_continuous_updates()
        test_blending_effect()
        
        print("\nAll tests completed successfully!")
        
    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc() 