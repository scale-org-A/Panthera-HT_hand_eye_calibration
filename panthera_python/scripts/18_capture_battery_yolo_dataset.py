#!/usr/bin/env python3
"""
使用 RealSense D405 采集 YOLO 电池数据集图片。

默认输出目录：
    panthera_python/datasets/battery_yolo/

目录结构：
    images/train
    images/val
    labels/train
    labels/val

按键：
    SPACE: 保存当前帧
    T: 切换到 train
    V: 切换到 val
    Q / ESC: 退出
"""

import argparse
import os
import time

import cv2
import numpy as np
import pyrealsense2 as rs


WIDTH = 640
HEIGHT = 480
FPS = 30


def parse_args():
    parser = argparse.ArgumentParser(description="Capture D405 images for YOLO battery dataset")
    default_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "datasets", "battery_yolo")
    )
    parser.add_argument(
        "--output",
        default=default_root,
        help="dataset root directory",
    )
    parser.add_argument(
        "--prefix",
        default="battery",
        help="saved filename prefix",
    )
    return parser.parse_args()


def ensure_dataset_dirs(root_dir):
    paths = {}
    for split in ("train", "val"):
        image_dir = os.path.join(root_dir, "images", split)
        label_dir = os.path.join(root_dir, "labels", split)
        os.makedirs(image_dir, exist_ok=True)
        os.makedirs(label_dir, exist_ok=True)
        paths[split] = {"images": image_dir, "labels": label_dir}
    return paths


def init_realsense():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)

    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)

    color_stream = profile.get_stream(rs.stream.color)
    intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
    print("相机初始化成功")
    print(f"  resolution: {intrinsics.width}x{intrinsics.height}")
    print(f"  fx={intrinsics.fx:.2f} fy={intrinsics.fy:.2f}")
    print(f"  cx={intrinsics.ppx:.2f} cy={intrinsics.ppy:.2f}")

    for _ in range(30):
        pipeline.wait_for_frames()

    return pipeline, align


def get_color_frame(pipeline, align):
    frames = pipeline.wait_for_frames()
    aligned_frames = align.process(frames)
    color_frame = aligned_frames.get_color_frame()
    if not color_frame:
        return None
    return np.asanyarray(color_frame.get_data())


def next_index(image_dir, prefix):
    max_index = -1
    for name in os.listdir(image_dir):
        if not name.startswith(prefix + "_") or not name.endswith(".jpg"):
            continue
        stem = os.path.splitext(name)[0]
        try:
            max_index = max(max_index, int(stem.split("_")[-1]))
        except ValueError:
            continue
    return max_index + 1


def save_sample(image, image_dir, label_dir, prefix, index):
    filename = f"{prefix}_{index:05d}.jpg"
    image_path = os.path.join(image_dir, filename)
    label_path = os.path.join(label_dir, f"{prefix}_{index:05d}.txt")

    cv2.imwrite(image_path, image)
    if not os.path.exists(label_path):
        with open(label_path, "w", encoding="utf-8"):
            pass
    return image_path


def main():
    args = parse_args()
    dataset_paths = ensure_dataset_dirs(args.output)
    current_split = "train"
    sample_index = {
        split: next_index(paths["images"], args.prefix)
        for split, paths in dataset_paths.items()
    }

    print(f"数据集目录: {args.output}")
    print("按键说明:")
    print("  SPACE 保存当前帧")
    print("  T 保存到 train")
    print("  V 保存到 val")
    print("  Q / ESC 退出")

    pipeline, align = init_realsense()
    window_name = "D405 Battery Dataset Capture"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, WIDTH, HEIGHT)

    last_saved_text = "none"
    last_saved_until = 0.0

    try:
        while True:
            color_image = get_color_frame(pipeline, align)
            if color_image is None:
                continue

            display = color_image.copy()
            cv2.putText(
                display,
                f"split={current_split} next={sample_index[current_split]:05d}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                display,
                "SPACE save | T train | V val | Q quit",
                (10, HEIGHT - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if time.time() < last_saved_until:
                cv2.putText(
                    display,
                    f"saved: {last_saved_text}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 220, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("t"), ord("T")):
                current_split = "train"
            elif key in (ord("v"), ord("V")):
                current_split = "val"
            elif key == 32:
                path_info = dataset_paths[current_split]
                saved_path = save_sample(
                    color_image,
                    path_info["images"],
                    path_info["labels"],
                    args.prefix,
                    sample_index[current_split],
                )
                last_saved_text = os.path.basename(saved_path)
                last_saved_until = time.time() + 1.5
                print(f"[{current_split}] saved {saved_path}")
                sample_index[current_split] += 1

    finally:
        cv2.destroyAllWindows()
        pipeline.stop()


if __name__ == "__main__":
    main()
