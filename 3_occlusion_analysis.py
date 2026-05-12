"""
任务2.3: 遮挡与ID跳变分析
分析跟踪算法在面对遮挡、密集交汇等场景时的表现
"""

import cv2
import json
import numpy as np
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import seaborn as sns

class OcclusionAnalyzer:
    """遮挡分析器"""
    
    def __init__(self, video_path, tracking_json_path):
        """
        初始化分析器
        
        Args:
            video_path: 原视频路径
            tracking_json_path: 跟踪数据JSON路径
        """
        self.video_path = video_path
        self.tracking_json_path = tracking_json_path
        
        # 加载跟踪数据
        with open(tracking_json_path, 'r', encoding='utf-8') as f:
            self.tracking_data = json.load(f)
    
    def find_occlusion_frames(self, min_overlap_ratio=0.3, min_detections=3):
        """
        找到可能存在遮挡的帧
        
        Args:
            min_overlap_ratio: 最小重叠比例
            min_detections: 最小检测数量
            
        Returns:
            包含可能遮挡的帧列表
        """
        occlusion_frames = []
        
        for frame_id_str, frame_data in self.tracking_data.items():
            frame_id = int(frame_id_str)
            detections = frame_data['detections']
            
            # 检查检测数量
            if len(detections) < min_detections:
                continue
            
            # 计算边框重叠
            overlap_count = 0
            for i, det1 in enumerate(detections):
                for det2 in detections[i+1:]:
                    overlap_ratio = self._calculate_iou(
                        det1['bbox'],
                        det2['bbox']
                    )
                    if overlap_ratio > min_overlap_ratio:
                        overlap_count += 1
            
            if overlap_count > 0:
                occlusion_frames.append({
                    'frame_id': frame_id,
                    'num_detections': len(detections),
                    'overlap_count': overlap_count,
                    'detections': detections
                })
        
        return sorted(occlusion_frames, key=lambda x: x['overlap_count'], reverse=True)
    
    def analyze_id_stability(self, window_size=5):
        """
        分析ID稳定性
        
        Args:
            window_size: 时间窗口大小
            
        Returns:
            ID跳变事件列表
        """
        id_jumps = []
        
        # 跟踪每个ID的连续性
        id_sequences = defaultdict(list)
        
        for frame_id_str in sorted(self.tracking_data.keys(), key=lambda x: int(x)):
            frame_id = int(frame_id_str)
            detections = self.tracking_data[frame_id_str]['detections']
            
            for det in detections:
                track_id = det['track_id']
                id_sequences[track_id].append(frame_id)
        
        # 检测ID跳变（ID消失后又出现）
        for track_id, frames in id_sequences.items():
            frames = sorted(frames)
            
            # 检测间隔
            for i in range(1, len(frames)):
                gap = frames[i] - frames[i-1]
                
                if gap > 1:  # 存在间隔
                    id_jumps.append({
                        'track_id': track_id,
                        'frame_before': frames[i-1],
                        'frame_after': frames[i],
                        'gap': gap,
                        'severity': 'high' if gap > window_size else 'medium'
                    })
        
        return sorted(id_jumps, key=lambda x: x['gap'], reverse=True)
    
    def visualize_occlusion_frames(self, occlusion_frames_info, num_frames=3, output_dir="occlusion_analysis"):
        """
        可视化遮挡帧
        
        Args:
            occlusion_frames_info: 遮挡帧信息列表
            num_frames: 显示的帧数（连续3-4帧）
            output_dir: 输出目录
        """
        Path(output_dir).mkdir(exist_ok=True)
        
        if not occlusion_frames_info:
            print("未找到遮挡帧")
            return
        
        # 选择重叠最多的帧
        target_frame_id = occlusion_frames_info[0]['frame_id']
        
        cap = cv2.VideoCapture(self.video_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        frames_to_visualize = []
        
        # 提取连续的帧（前后各取一些）
        for offset in range(-1, num_frames - 1):
            frame_id = target_frame_id + offset
            
            if frame_id < 1:
                continue
            
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id - 1)
            ret, frame = cap.read()
            
            if not ret:
                continue
            
            # 添加跟踪信息
            frame_key = str(frame_id)
            if frame_key in self.tracking_data:
                frame_with_tracking = self._draw_detailed_tracking(
                    frame.copy(),
                    self.tracking_data[frame_key]['detections'],
                    frame_id
                )
                frames_to_visualize.append((frame_id, frame_with_tracking))
        
        cap.release()
        
        # 创建拼接图
        if frames_to_visualize:
            self._create_composite_visualization(
                frames_to_visualize,
                output_dir,
                occlusion_frames_info[0]
            )
    
    def _draw_detailed_tracking(self, frame, detections, frame_id):
        """绘制详细的跟踪信息"""
        
        # 颜色生成
        colors = self._generate_colors(100)
        
        for det in detections:
            track_id = det['track_id']
            x1, y1, x2, y2 = map(int, det['bbox'])
            color = colors[track_id % len(colors)]
            
            # 绘制边框
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # 绘制ID和类别
            label = f"ID:{track_id} {det['class_name']}"
            cv2.putText(
                frame, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )
            
            # 绘制中心点
            center_x, center_y = map(int, det['center'])
            cv2.circle(frame, (center_x, center_y), 5, color, -1)
        
        # 添加帧编号
        cv2.putText(
            frame, f"Frame: {frame_id}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 255, 0), 2
        )
        
        return frame
    
    def _create_composite_visualization(self, frames_list, output_dir, occlusion_info):
        """创建合成的可视化图像"""
        
        fig, axes = plt.subplots(1, len(frames_list), figsize=(20, 6))
        
        if len(frames_list) == 1:
            axes = [axes]
        
        for idx, (frame_id, frame) in enumerate(frames_list):
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            axes[idx].imshow(frame_rgb)
            axes[idx].set_title(f"Frame {frame_id}")
            axes[idx].axis('off')
        
        plt.suptitle(
            f"遮挡分析 - 最大重叠数: {occlusion_info['overlap_count']}, "
            f"检测数: {occlusion_info['num_detections']}",
            fontsize=14
        )
        plt.tight_layout()
        
        output_path = f"{output_dir}/occlusion_frames.png"
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        print(f"可视化已保存到: {output_path}")
    
    def generate_analysis_report(self, output_file="occlusion_analysis_report.txt"):
        """生成分析报告"""
        
        # 查找遮挡帧
        occlusion_frames = self.find_occlusion_frames()
        
        # 分析ID稳定性
        id_jumps = self.analyze_id_stability()
        
        # 生成报告
        report = []
        report.append("=" * 60)
        report.append("多目标跟踪 - 遮挡与ID跳变分析报告")
        report.append("=" * 60)
        report.append("")
        
        # 第一部分：遮挡分析
        report.append("【第一部分：遮挡分析】")
        report.append(f"总遮挡帧数: {len(occlusion_frames)}")
        
        if occlusion_frames:
            report.append("\n Top 5 遮挡最严重的帧:")
            for i, frame_info in enumerate(occlusion_frames[:5]):
                report.append(f"  {i+1}. 帧 #{frame_info['frame_id']}: "
                            f"检测数={frame_info['num_detections']}, "
                            f"重叠对数={frame_info['overlap_count']}")
        
        report.append("")
        
        # 第二部分：ID跳变分析
        report.append("【第二部分：ID跳变分析】")
        report.append(f"总ID跳变数: {len(id_jumps)}")
        
        if id_jumps:
            report.append("\nTop 5 ID跳变:")
            for i, jump in enumerate(id_jumps[:5]):
                report.append(f"  {i+1}. ID #{jump['track_id']}: "
                            f"在帧 {jump['frame_before']} 消失, "
                            f"在帧 {jump['frame_after']} 重现 (间隔={jump['gap']} 帧)")
        
        report.append("")
        
        # 第三部分：理论分析
        report.append("【第三部分：理论分析】")
        report.append("""
跟踪算法在遮挡场景中的挑战:

1. 运动预测困难:
   - 当目标被遮挡时，算法无法直接获得目标特征
   - 运动模型必须基于历史轨迹进行外推预测
   - 如果目标突然改变方向或速度，预测会失败

2. 特征关联失败:
   - 遮挡导致特征不完整或扭曲
   - 外观特征匹配可能错误关联到其他目标
   - 置信度下降导致目标被丢弃

3. ID跳变的原因:
   - 目标完全遮挡，无法检测 → 在匹配时找不到对应
   - 检测漂移或误检 → 与错误目标关联
   - 跟踪器参数不匹配 → IOU阈值或置信度设置不当

4. 改进方向:
   - 使用更好的运动模型（Kalman Filter改进）
   - 提高检测模型的鲁棒性
   - 使用多种特征（外观+运动+空间）
   - 采用更复杂的关联算法（Hungarian, Min-cost flow）
        """)
        
        # 保存报告
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report))
        
        print(f"分析报告已保存到: {output_file}")
        print('\n'.join(report))
    
    @staticmethod
    def _calculate_iou(box1, box2):
        """计算两个边框的IOU"""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        # 计算交集
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # 计算并集
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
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

def main():
    # ===== 配置 =====
    VIDEO_PATH = "runs/detect/runs/train/custom_yolo_model/video_tracked.mp4"
    TRACKING_JSON = "runs/detect/runs/train/custom_yolo_model/video_tracked_tracking.json"
    
    # 检查文件
    if not Path(VIDEO_PATH).exists() or not Path(TRACKING_JSON).exists():
        print(f"请先运行视频跟踪脚本")
        print(f"所需文件: {VIDEO_PATH}, {TRACKING_JSON}")
        return
    
    # 初始化分析器
    analyzer = OcclusionAnalyzer(VIDEO_PATH, TRACKING_JSON)
    
    # 查找遮挡帧
    print("正在查找遮挡帧...")
    occlusion_frames = analyzer.find_occlusion_frames()
    
    # 可视化遮挡帧
    if occlusion_frames:
        print(f"找到 {len(occlusion_frames)} 个遮挡帧")
        print("正在生成可视化...")
        analyzer.visualize_occlusion_frames(occlusion_frames, num_frames=4)
    else:
        print("未找到遮挡帧")
    
    # 生成分析报告
    analyzer.generate_analysis_report()

if __name__ == "__main__":
    main()
