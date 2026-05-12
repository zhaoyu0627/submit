"""
任务2.4: 越线计数
在视频中设定虚拟线，统计跨越该线的物体总数
"""

import cv2
import json
import numpy as np
from pathlib import Path
from collections import defaultdict

class LineCountingTracker:
    """越线计数追踪器"""
    
    def __init__(self, video_path, tracking_json_path, line_position='middle', direction='both'):
        """
        初始化越线计数器
        
        Args:
            video_path: 视频路径
            tracking_json_path: 跟踪数据JSON路径
            line_position: 线的位置 ('top', 'middle', 'bottom', 'left', 'right', 'custom')
            direction: 计数方向 ('up', 'down', 'left', 'right', 'both')
        """
        self.video_path = video_path
        self.tracking_json_path = tracking_json_path
        self.line_position = line_position
        self.direction = direction
        
        # 加载跟踪数据
        with open(tracking_json_path, 'r', encoding='utf-8') as f:
            self.tracking_data = json.load(f)
        
        # 获取视频尺寸
        cap = cv2.VideoCapture(video_path)
        self.frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = int(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        
        # 设定计数线
        self.line_start, self.line_end = self._set_line_position()
        
        # 跟踪越线信息
        self.line_crossings = defaultdict(list)  # {track_id: [crossing_frames]}
        self.crossed_ids = set()  # 已越线的ID集合
    
    def _set_line_position(self):
        """设置计数线的位置"""
        
        if self.line_position == 'middle':
            # 水平中线
            y = self.frame_height // 2
            return (0, y), (self.frame_width, y)
        
        elif self.line_position == 'top':
            # 顶部水平线
            y = int(self.frame_height * 0.25)
            return (0, y), (self.frame_width, y)
        
        elif self.line_position == 'bottom':
            # 底部水平线
            y = int(self.frame_height * 0.75)
            return (0, y), (self.frame_width, y)
        
        elif self.line_position == 'left':
            # 左边竖线
            x = int(self.frame_width * 0.25)
            return (x, 0), (x, self.frame_height)
        
        elif self.line_position == 'right':
            # 右边竖线
            x = int(self.frame_width * 0.75)
            return (x, 0), (x, self.frame_height)
        
        elif self.line_position == 'custom':
            # 自定义位置（默认为中点）
            x = self.frame_width // 2
            y = self.frame_height // 2
            return (x, 0), (x, self.frame_height)
        
        else:
            # 默认水平中线
            y = self.frame_height // 2
            return (0, y), (self.frame_width, y)
    
    def set_custom_line(self, x1, y1, x2, y2):
        """设置自定义线的位置"""
        self.line_start = (x1, y1)
        self.line_end = (x2, y2)
    
    def analyze_line_crossings(self, threshold_distance=10):
        """
        分析目标越线情况
        
        Args:
            threshold_distance: 目标中心到线的距离阈值
        """
        
        # 追踪每个ID的位置序列
        id_trajectories = defaultdict(list)
        
        for frame_id_str in sorted(self.tracking_data.keys(), key=lambda x: int(x)):
            frame_id = int(frame_id_str)
            detections = self.tracking_data[frame_id_str]['detections']
            
            for det in detections:
                track_id = det['track_id']
                center = det['center']
                id_trajectories[track_id].append({
                    'frame': frame_id,
                    'center': center,
                    'distance_to_line': self._point_to_line_distance(center)
                })
        
        # 检测越线事件
        for track_id, trajectory in id_trajectories.items():
            
            for i in range(1, len(trajectory)):
                prev_pos = trajectory[i-1]
                curr_pos = trajectory[i]
                
                prev_dist = prev_pos['distance_to_line']
                curr_dist = curr_pos['distance_to_line']
                
                # 检测是否越过线（距离符号改变）
                if prev_dist * curr_dist < 0:  # 符号相反表示越过线
                    crossing_frame = curr_pos['frame']
                    
                    # 确定越线方向
                    crossing_direction = self._determine_crossing_direction(
                        prev_pos['center'],
                        curr_pos['center']
                    )
                    
                    self.line_crossings[track_id].append({
                        'frame': crossing_frame,
                        'direction': crossing_direction,
                        'from': prev_pos['center'],
                        'to': curr_pos['center']
                    })
                    
                    self.crossed_ids.add(track_id)
        
        return self.line_crossings
    
    def _point_to_line_distance(self, point):
        """计算点到线的有向距离"""
        
        x, y = point
        x1, y1 = self.line_start
        x2, y2 = self.line_end
        
        # 计算直线的方程：ax + by + c = 0
        a = y2 - y1
        b = x1 - x2
        c = x2 * y1 - x1 * y2
        
        # 计算距离（带符号）
        denominator = np.sqrt(a**2 + b**2)
        if denominator == 0:
            return 0
        
        distance = (a * x + b * y + c) / denominator
        return distance
    
    def _determine_crossing_direction(self, prev_center, curr_center):
        """确定越线的方向"""
        
        x1, y1 = prev_center
        x2, y2 = curr_center
        
        # 判断是水平线还是竖线
        line_x1, line_y1 = self.line_start
        line_x2, line_y2 = self.line_end
        
        # 水平线：y值相同
        if abs(line_y2 - line_y1) < 1:
            if y2 > y1:
                return 'down'
            else:
                return 'up'
        
        # 竖线：x值相同
        elif abs(line_x2 - line_x1) < 1:
            if x2 > x1:
                return 'right'
            else:
                return 'left'
        
        # 斜线
        else:
            if x2 > x1 and y2 > y1:
                return 'down-right'
            elif x2 > x1 and y2 < y1:
                return 'up-right'
            elif x2 < x1 and y2 > y1:
                return 'down-left'
            else:
                return 'up-left'
    
    def create_annotated_video(self, output_path="output_line_counting.mp4"):
        """
        创建带越线计数的视频
        
        Args:
            output_path: 输出视频路径
        """
        
        # 分析越线
        self.analyze_line_crossings()
        
        # 打开视频
        cap = cv2.VideoCapture(self.video_path)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(
            output_path,
            fourcc,
            self.fps,
            (self.frame_width, self.frame_height)
        )
        
        frame_count = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        colors = self._generate_colors(100)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # 绘制计数线
            self._draw_line(frame)
            
            # 绘制跟踪信息和越线信息
            frame_key = str(frame_count)
            if frame_key in self.tracking_data:
                detections = self.tracking_data[frame_key]['detections']
                
                for det in detections:
                    track_id = det['track_id']
                    x1, y1, x2, y2 = map(int, det['bbox'])
                    color = colors[track_id % len(colors)]
                    
                    # 绘制检测框
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # 绘制ID
                    cv2.putText(
                        frame, f"ID:{track_id}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
                    )
                    
                    # 如果此ID已越线，标记为特殊颜色
                    if track_id in self.crossed_ids:
                        cv2.putText(
                            frame, "CROSSED",
                            (x1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                        )
            
            # 绘制计数统计
            self._draw_counting_stats(frame)
            
            writer.write(frame)
            
            if frame_count % 30 == 0:
                print(f"处理: {frame_count}/{total_frames} 帧")
        
        cap.release()
        writer.release()
        
        print(f"越线计数视频已保存到: {output_path}")
    
    def _draw_line(self, frame):
        """在图像上绘制计数线"""
        x1, y1 = self.line_start
        x2, y2 = self.line_end
        
        # 绘制线
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        
        # 绘制标签
        mid_x = (x1 + x2) // 2
        mid_y = (y1 + y2) // 2
        cv2.putText(
            frame, "Counting Line",
            (mid_x - 50, mid_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
        )
    
    def _draw_counting_stats(self, frame):
        """绘制计数统计信息"""
        
        total_count = len(self.crossed_ids)
        
        # 绘制背景
        cv2.rectangle(frame, (10, 10), (300, 60), (0, 0, 0), -1)
        
        # 绘制计数文本
        text = f"Total Crossings: {total_count}"
        cv2.putText(
            frame, text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
        )
    
    def generate_counting_report(self, output_file="line_counting_report.txt"):
        """生成越线计数报告"""
        
        # 分析越线
        self.analyze_line_crossings()
        
        report = []
        report.append("=" * 60)
        report.append("越线计数分析报告")
        report.append("=" * 60)
        report.append("")
        
        report.append(f"计数线位置: {self.line_position}")
        report.append(f"线的坐标: {self.line_start} -> {self.line_end}")
        report.append(f"统计方向: {self.direction}")
        report.append("")
        
        report.append(f"总越线数: {len(self.crossed_ids)}")
        report.append("")
        
        if self.line_crossings:
            report.append("详细越线记录:")
            report.append("")
            
            for track_id in sorted(self.crossed_ids):
                crossings = self.line_crossings[track_id]
                report.append(f"ID #{track_id}: 越线次数 {len(crossings)}")
                
                for crossing in crossings:
                    report.append(f"  - 帧 #{crossing['frame']}: "
                                f"方向 {crossing['direction']}")
        else:
            report.append("未检测到越线事件")
        
        report.append("")
        report.append("=" * 60)
        
        # 保存报告
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report))
        
        print(f"越线计数报告已保存到: {output_file}")
        print('\n'.join(report))
    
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
    VIDEO_PATH = "E:\\作业\\dl\\trafic_data\\video.mp4"
    TRACKING_JSON = "runs/detect/runs/train/custom_yolo_model/video_tracked_tracking.json"
    
    # 检查文件
    if not Path(VIDEO_PATH).exists() or not Path(TRACKING_JSON).exists():
        print(f"请先运行视频跟踪脚本")
        print(f"所需文件: {VIDEO_PATH}, {TRACKING_JSON}")
        return
    
    # ===== 选择计数线位置 =====
    # 可选: 'top', 'middle', 'bottom', 'left', 'right', 'custom'
    line_position = 'middle'
    
    # 初始化越线计数器
    counter = LineCountingTracker(
        VIDEO_PATH,
        TRACKING_JSON,
        line_position=line_position,
        direction='both'
    )
    
    # 如果需要自定义线的位置，取消注释下面的代码
    # counter.set_custom_line(100, 200, 1000, 200)  # (x1, y1, x2, y2)
    
    # 创建带越线计数的视频
    print("正在生成越线计数视频...")
    counter.create_annotated_video(output_path='runs/detect/runs/train/custom_yolo_model/video_line_counted.mp4')
    
    # 生成报告
    counter.generate_counting_report(output_file='runs/detect/runs/train/custom_yolo_model/line_counting_report.txt')

if __name__ == "__main__":
    main()
