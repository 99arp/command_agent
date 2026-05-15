#!/usr/bin/env python3

from pathlib import Path

import rclpy

from .monitor import STLDistanceMonitor
from .ros_monitor import STLCGDistanceMonitor
from .visualizer import STLRuntimeVisualizer


def main(args=None):
    rclpy.init(args=args)
    output_dir = Path(__file__).with_name("stl_viz")
    visualizer = STLRuntimeVisualizer(output_dir=output_dir)
    node = STLCGDistanceMonitor(
        monitor_factory=STLDistanceMonitor,
        visualizer=visualizer,
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
