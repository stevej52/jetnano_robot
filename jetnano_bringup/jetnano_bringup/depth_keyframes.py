# Copyright 2026 stevej52
# Licensed under the Apache License, Version 2.0. See LICENSE.
"""Save depth and colour keyframes while a drive is recorded, for the 3D house map.

    ros2 run jetnano_bringup depth_keyframes OUT_DIR [--period 0.5] [--max 4000] [--no-color]

drive_record.sh starts this beside the recorder and stops it with SIGTERM. H2-Host pulls the
folder with the drive and fuses the frames into the house's 3D map, using the poses from the
drive's own /tf (so nothing here looks up TF).

Why keyframes and not the live 3D map: nvblox on the robot forgets everything more than 3 m
away (ghost walls, 2026-09-29) and does not build its mesh while she drives (GPU crash,
2026-10-04). Why this is cheap: both streams are taken best effort, one message deep, as raw
bytes; only the two frames a second that are kept are ever decoded.

Writes into OUT_DIR:
    depth_<stamp ns>.png     16-bit, millimetres (the projector-on depth frames nvblox uses)
    color_<stamp ns>.jpg     the camera's own JPEG, the newest one when the depth frame came
    frames.csv               one line per keyframe: stamps, files, frame ids
    camera_info.json         both cameras' intrinsics, once
"""
import argparse
import json
import os
import signal
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CameraInfo, CompressedImage, Image

DEPTH = '/camera/realsense_splitter_node/output/depth'
DEPTH_INFO = '/camera/depth/camera_info'
COLOR = '/camera/color/image_raw/compressed'
COLOR_INFO = '/camera/color/camera_info'


def stamp_ns(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def info_dict(m):
    return {'frame_id': m.header.frame_id, 'width': m.width, 'height': m.height, 'k': list(m.k), 'd': list(m.d),
            'distortion_model': m.distortion_model}


class DepthKeyframes(Node):
    def __init__(self, out, period, max_frames, color):
        super().__init__('depth_keyframes')
        self.out, self.period, self.max_frames = out, period, max_frames
        os.makedirs(out, exist_ok=True)
        self.csv = open(os.path.join(out, 'frames.csv'), 'a', buffering=1)
        if self.csv.tell() == 0:
            self.csv.write('index,depth_stamp_ns,depth_file,color_stamp_ns,color_file,depth_frame,color_frame\n')
        self.saved, self.seen_depth, self.seen_color = 0, 0, 0
        self.last_save = 0.0
        self.color_raw = None
        self.info = {}
        self.t0 = time.monotonic()
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(Image, DEPTH, self.on_depth, qos, raw=True)
        if color:
            self.create_subscription(CompressedImage, COLOR, self.on_color, qos, raw=True)
        self.info_subs = {
            'depth': self.create_subscription(CameraInfo, DEPTH_INFO, lambda m: self.on_info('depth', m), qos),
            'color': self.create_subscription(CameraInfo, COLOR_INFO, lambda m: self.on_info('color', m), qos)}

    def on_info(self, which, m):
        if which in self.info:
            return
        self.info[which] = info_dict(m)
        with open(os.path.join(self.out, 'camera_info.json'), 'w') as f:
            json.dump(self.info, f, indent=1)
        self.destroy_subscription(self.info_subs.pop(which))

    def on_color(self, raw):
        self.seen_color += 1
        self.color_raw = raw                              # kept as bytes; decoded only if used

    def on_depth(self, raw):
        self.seen_depth += 1
        now = time.monotonic()
        if now - self.last_save < self.period or self.saved >= self.max_frames:
            return
        self.last_save = now
        m = deserialize_message(raw, Image)
        if m.encoding not in ('16UC1', 'mono16'):
            self.get_logger().error(f'depth encoding {m.encoding}: expected 16UC1, not saving', once=True)
            return
        depth = np.frombuffer(m.data, dtype='>u2' if m.is_bigendian else '<u2').reshape(m.height, m.width)
        d_ns = stamp_ns(m.header)
        d_file = f'depth_{d_ns}.png'
        ok, png = cv2.imencode('.png', depth, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            return
        with open(os.path.join(self.out, d_file), 'wb') as f:
            f.write(png.tobytes())
        c_ns, c_file, c_frame = '', '', ''
        if self.color_raw is not None:
            c = deserialize_message(self.color_raw, CompressedImage)
            c_ns, c_frame = stamp_ns(c.header), c.header.frame_id
            c_file = f'color_{c_ns}.jpg'
            with open(os.path.join(self.out, c_file), 'wb') as f:
                f.write(bytes(c.data))
        self.csv.write(f'{self.saved},{d_ns},{d_file},{c_ns},{c_file},{m.header.frame_id},{c_frame}\n')
        self.saved += 1

    def summary(self):
        t = max(1e-3, time.monotonic() - self.t0)
        return (f'{self.saved} keyframes in {t:.0f} s; depth seen {self.seen_depth} ({self.seen_depth / t:.1f} Hz), '
                f'colour seen {self.seen_color} ({self.seen_color / t:.1f} Hz); intrinsics {sorted(self.info)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('out')
    ap.add_argument('--period', type=float, default=0.5, help='seconds between keyframes')
    ap.add_argument('--max', type=int, default=4000, help='stop saving after this many (about 33 minutes at 0.5 s)')
    ap.add_argument('--no-color', action='store_true')
    args = ap.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    rclpy.init()
    node = DepthKeyframes(args.out, args.period, args.max, not args.no_color)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        line = node.summary()
        with open(os.path.join(args.out, 'summary.txt'), 'w') as f:
            f.write(line + '\n')
        print('depth_keyframes:', line, flush=True)
        node.csv.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
