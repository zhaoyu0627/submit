"""
任务2.2: 视频推理与多目标跟踪
使用YOLOv8内置的tracking功能进行逐帧推理
"""

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import json
from collections import defaultdict

class VideoTracker:
    """视频跟踪器"""
    
    def __init__(self, model_path, conf=0.5, iou=0.5):
        """
        初始化跟踪器
        
        Args:
            model_path: 训练好的YOLOv8模型路径
            conf: 置信度阈值
            iou: NMS IOU阈值
        """
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.track_history = defaultdict(list)  # 存储跟踪历史
        
    def process_video(self, video_path, output_path=None, save_json=True):
        """
        处理视频，进行目标检测与跟踪
        
        Args:
            video_path: 输入视频路径
            output_path: 输出视频路径（如果为None则不保存）
            save_json: 是否保存跟踪数据为JSON
            
        Returns:
            跟踪数据字典
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"无法打开视频: {video_path}")
            return None
        
        # 获取视频属性
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"视频属性: {frame_width}x{frame_height}, FPS: {fps}, 总帧数: {total_frames}")
        
        # 初始化视频写入器
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        
        # 跟踪数据存储
        tracking_data = {}
        frame_count = 0
        
        # 颜色映射（用不同颜色显示不同ID）
        colors = self._generate_colors(100)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # 运行追踪推理
            results = self.model.track(
                frame,
                conf=self.conf,
                iou=self.iou,
                persist=True,  # 保持跟踪ID
                tracker='botsort.yaml'  # 使用botsort跟踪器
            )
            
            # 绘制检测结果
            annotated_frame = self._draw_tracking_results(
                frame.copy(),
                results[0],
                colors
            )
            
            # 保存跟踪数据
            frame_data = self._extract_track_data(results[0], frame_count)
            tracking_data[frame_count] = frame_data
            
            # 显示处理进度
            if frame_count % 30 == 0:
                print(f"处理中: {frame_count}/{total_frames} 帧")
            
            # 写入视频
            if writer:
                writer.write(annotated_frame)
            
            # 显示视频（可选）
            # cv2.imshow('Tracking', annotated_frame)
            # if cv2.waitKey(1) & 0xFF == ord('q'):
            #     break
        
        # 释放资源
        cap.release()
        if writer:
            writer.release()
        
        print(f"视频处理完成! 共处理 {frame_count} 帧")
        
        # 保存跟踪数据
        if save_json:
            json_path = output_path.replace('.mp4', '_tracking.json') if output_path else 'tracking_data.json'
            self._save_tracking_data(tracking_data, json_path)
        
        return tracking_data
    
    def _extract_track_data(self, result, frame_id):
        """提取单帧的跟踪数据"""
        data = {
            'frame_id': frame_id,
            'detections': []
        }
        
        if result.boxes and result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            ids = result.boxes.id.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            
            for box, cls_id, track_id, conf in zip(boxes, classes, ids, confs):
                x1, y1, x2, y2 = box
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                
                detection = {
                    'track_id': int(track_id),
                    'class_id': int(cls_id),
                    'class_name': result.names[int(cls_id)],
                    'confidence': float(conf),
                    'bbox': [float(x1), float(y1), float(x2), float(y2)],
                    'center': [float(center_x), float(center_y)],
                    'width': float(x2 - x1),
                    'height': float(y2 - y1)
                }
                data['detections'].append(detection)
                
                # 记录跟踪历史
                self.track_history[int(track_id)].append({
                    'frame': frame_id,
                    'center': [float(center_x), float(center_y)]
                })
        
        return data
    
    def _draw_tracking_results(self, frame, result, colors):
        """在帧上绘制追踪结果"""
        
        if result.boxes and result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            ids = result.boxes.id.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            
            for box, cls_id, track_id, conf in zip(boxes, classes, ids, confs):
                x1, y1, x2, y2 = map(int, box)
                track_id = int(track_id)
                cls_name = result.names[int(cls_id)]
                
                # 获取该ID的颜色
                color = colors[track_id % len(colors)]
                
                # 绘制边框
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # 绘制类别和ID标签
                label = f"ID:{track_id} {cls_name} {conf:.2f}"
                cv2.putText(
                    frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                )
                
                # 绘制中心点
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                cv2.circle(frame, (center_x, center_y), 3, color, -1)
        
        return frame
    
    @staticmethod
    def _generate_colors(num_colors):
        """生成颜色列表"""
        colors = []
        for i in range(num_colors):
            hue = (i * 180 // num_colors) % 180
            hsv = np.uint8([[[hue, 255, 255]]])
            bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
            colors.append(tuple(map(int, bgr)))
        return colors
    
    @staticmethod
    def _save_tracking_data(data, json_path):
        """保存跟踪数据为JSON"""
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        print(f"跟踪数据已保存到: {json_path}")

def main():
    # ===== 配置 =====
    MODEL_PATH = "runs/detect/runs/train/custom_yolo_model/weights/best.pt"  # 使用训练好的模型
    VIDEO_PATH = "E:\\作业\\dl\\trafic_data\\video.mp4"  # 测试视频路径
    OUTPUT_PATH = "runs/detect/runs/train/custom_yolo_model/video_tracked.mp4"
    
    # 检查模型文件
    if not Path(MODEL_PATH).exists():
        print(f"模型文件不存在: {MODEL_PATH}")
        print("请先运行训练脚本或提供正确的模型路径")
        return
    
    # 检查视频文件
    if not Path(VIDEO_PATH).exists():
        print(f"视频文件不存在: {VIDEO_PATH}")
        print("请提供测试视频文件")
        return
    
    # 初始化追踪器
    tracker = VideoTracker(MODEL_PATH, conf=0.5, iou=0.5)
    
    # 处理视频
    tracking_data = tracker.process_video(
        VIDEO_PATH,
        output_path=OUTPUT_PATH,
        save_json=True
    )
    
    # 输出统计信息
    if tracking_data:
        unique_ids = set()
        total_detections = 0
        
        for frame_data in tracking_data.values():
            total_detections += len(frame_data['detections'])
            for det in frame_data['detections']:
                unique_ids.add(det['track_id'])
        
        print(f"\n统计信息:")
        print(f"总检测数: {total_detections}")
        print(f"唯一ID数: {len(unique_ids)}")
        print(f"检测到的车辆ID: {sorted(unique_ids)}")

if __name__ == "__main__":
    main()
