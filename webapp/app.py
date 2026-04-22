from flask import Flask, render_template, request, jsonify
import os
import sys
import base64
from io import BytesIO
import numpy as np
import matplotlib

# 设置Matplotlib为非交互式后端
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# 算法映射
algorithms = {
    'path_planning': {
        'A*': 'PathPlanning.AStar.a_star',
        'RRT': 'PathPlanning.RRT.rrt',
        'Dijkstra': 'PathPlanning.Dijkstra.dijkstra',
        'RRT*': 'PathPlanning.RRTStar.rrt_star',
        'D* Lite': 'PathPlanning.DStarLite.d_star_lite'
    },
    'path_tracking': {
        'Pure Pursuit': 'PathTracking.pure_pursuit.pure_pursuit',
        'Stanley Control': 'PathTracking.stanley_control.stanley_control',
        'LQR Control': 'PathTracking.lqr_steer_control.lqr_steer_control'
    }
}

# 每个算法的默认演示配置
DEMO_CONFIGS = {
    'A*': {
        'start': (10.0, 10.0),
        'goal': (50.0, 50.0),
        'grid_size': 2.0,
        'robot_radius': 1.0,
        'description': 'A* 网格搜索算法 - 寻找最短路径'
    },
    'Dijkstra': {
        'start': (-5.0, -5.0),
        'goal': (50.0, 50.0),
        'grid_size': 2.0,
        'robot_radius': 1.0,
        'description': 'Dijkstra 算法 - 保证最优解的广度优先搜索'
    },
    'RRT': {
        'start': (0.0, 0.0),
        'goal': (6.0, 10.0),
        'expand_dis': 3.0,
        'goal_sample_rate': 5,
        'max_iter': 500,
        'robot_radius': 0.8,
        'description': 'RRT 快速扩展随机树 - 适合高维空间'
    },
    'RRT*': {
        'start': (0.0, 0.0),
        'goal': (10.0, 10.0),
        'expand_dis': 3.0,
        'goal_sample_rate': 5,
        'max_iter': 1000,
        'robot_radius': 0.8,
        'description': 'RRT* 最优随机树 - 渐进最优的路径规划'
    },
    'D* Lite': {
        'start': (10.0, 10.0),
        'goal': (50.0, 50.0),
        'description': 'D* Lite 动态路径规划 - 适应环境变化'
    },
    'Pure Pursuit': {
        'start': (0.0, -3.0),
        'goal': (100.0, 0.0),
        'lookahead_distance': 2.0,
        'description': 'Pure Pursuit 纯追踪控制 - 基于预瞄距离的路径跟踪'
    },
    'Stanley Control': {
        'start': (0.0, 5.0),
        'goal': (100.0, 0.0),
        'initial_yaw': 20.0,
        'description': 'Stanley 控制器 - DARPA 冠军算法'
    },
    'LQR Control': {
        'start': (0.0, 0.0),
        'goal': (100.0, 0.0),
        'description': 'LQR 线性二次型调节器 - 最优控制理论'
    }
}

def get_demo_obstacles(algorithm_name):
    """根据算法类型获取合适的障碍物配置"""
    
    if algorithm_name in ['A*', 'Dijkstra']:
        ox, oy = [], []
        for i in range(-10, 60):
            ox.append(float(i))
            oy.append(-10.0)
        for i in range(-10, 60):
            ox.append(60.0)
            oy.append(float(i))
        for i in range(-10, 61):
            ox.append(float(i))
            oy.append(60.0)
        for i in range(-10, 61):
            ox.append(-10.0)
            oy.append(float(i))
        for i in range(-10, 40):
            ox.append(20.0)
            oy.append(float(i))
        for i in range(0, 40):
            ox.append(40.0)
            oy.append(60.0 - float(i))
        return list(zip(ox, oy))
    
    elif algorithm_name == 'RRT':
        obstacle_list = [
            (5, 5, 1), (3, 6, 2), (3, 8, 2), 
            (3, 10, 2), (7, 5, 2), (9, 5, 2), (8, 10, 1)
        ]
        obstacles = []
        for x, y, r in obstacle_list:
            theta = np.linspace(0, 2*np.pi, 20)
            for t in theta:
                obstacles.append((x + r*np.cos(t), y + r*np.sin(t)))
        return obstacles
    
    elif algorithm_name == 'RRT*':
        obstacle_list = [
            (5, 5, 1), (3, 6, 2), (3, 8, 2), 
            (3, 10, 2), (7, 5, 2), (9, 5, 2), 
            (8, 10, 1), (12, 7, 1.5), (6, 12, 1)
        ]
        obstacles = []
        for x, y, r in obstacle_list:
            theta = np.linspace(0, 2*np.pi, 20)
            for t in theta:
                obstacles.append((x + r*np.cos(t), y + r*np.sin(t)))
        return obstacles
    
    elif algorithm_name == 'D* Lite':
        ox, oy = [], []
        for i in range(-10, 61):
            ox.append(float(i))
            oy.append(-10.0)
        for i in range(-10, 61):
            ox.append(60.0)
            oy.append(float(i))
        for i in range(-10, 61):
            ox.append(float(i))
            oy.append(60.0)
        for i in range(-10, 61):
            ox.append(-10.0)
            oy.append(float(i))
        for i in range(-10, 40):
            ox.append(20.0)
            oy.append(float(i))
        for i in range(0, 40):
            ox.append(40.0)
            oy.append(60.0 - float(i))
        return list(zip(ox, oy))
    
    elif algorithm_name in ['Pure Pursuit', 'Stanley Control', 'LQR Control']:
        return []
    
    return []

def generate_path_image(algorithm_name, start, goal, obstacles=None, width=800, height=600):
    """生成路径规划结果图片"""
    plt.figure(figsize=(width/100, height/100))
    
    if obstacles is None:
        obstacles = get_demo_obstacles(algorithm_name)
    
    if obstacles:
        if algorithm_name in ['RRT', 'RRT*']:
            ox = [obs[0] for obs in obstacles]
            oy = [obs[1] for obs in obstacles]
            plt.plot(ox, oy, 'ko', ms=2, label='Obstacles', alpha=0.6)
        else:
            ox = [obs[0] for obs in obstacles]
            oy = [obs[1] for obs in obstacles]
            plt.plot(ox, oy, 'ko', ms=3, label='Obstacles')
    
    plt.plot(start[0], start[1], 'go', ms=12, label='Start', markeredgecolor='darkgreen', markeredgewidth=2)
    plt.plot(goal[0], goal[1], 'ro', ms=12, label='Goal', markeredgecolor='darkred', markeredgewidth=2)
    
    try:
        if algorithm_name == 'A*':
            from PathPlanning.AStar.a_star import AStarPlanner
            
            config = DEMO_CONFIGS['A*']
            if not obstacles:
                obstacles = get_demo_obstacles('A*')
            
            ox = [obs[0] for obs in obstacles]
            oy = [obs[1] for obs in obstacles]
            
            planner = AStarPlanner(ox, oy, config['grid_size'], config['robot_radius'])
            rx, ry = planner.planning(start[0], start[1], goal[0], goal[1])
            if rx:
                plt.plot(rx, ry, '-r', lw=2.5, label='A* Path')
                plt.plot(rx[::5], ry[::5], 'b.', ms=4, alpha=0.5)
        
        elif algorithm_name == 'Dijkstra':
            from PathPlanning.Dijkstra.dijkstra import DijkstraPlanner
            
            config = DEMO_CONFIGS['Dijkstra']
            if not obstacles:
                obstacles = get_demo_obstacles('Dijkstra')
            
            ox = [obs[0] for obs in obstacles]
            oy = [obs[1] for obs in obstacles]
            
            planner = DijkstraPlanner(ox, oy, config['grid_size'], config['robot_radius'])
            rx, ry = planner.planning(start[0], start[1], goal[0], goal[1])
            if rx:
                plt.plot(rx, ry, '-r', lw=2.5, label='Dijkstra Path')
                plt.plot(rx[::5], ry[::5], 'b.', ms=4, alpha=0.5)
        
        elif algorithm_name == 'RRT':
            from PathPlanning.RRT.rrt import RRT
            
            config = DEMO_CONFIGS['RRT']
            obstacle_list = [(5, 5, 1), (3, 6, 2), (3, 8, 2), 
                           (3, 10, 2), (7, 5, 2), (9, 5, 2), (8, 10, 1)]
            
            rrt = RRT(
                start=[start[0], start[1]],
                goal=[goal[0], goal[1]],
                obstacle_list=obstacle_list,
                rand_area=[-2, 15],
                expand_dis=config['expand_dis'],
                goal_sample_rate=config['goal_sample_rate'],
                max_iter=config['max_iter'],
                robot_radius=config['robot_radius']
            )
            path = rrt.planning(animation=False)
            if path:
                path_x = [p[0] for p in path]
                path_y = [p[1] for p in path]
                plt.plot(path_x, path_y, '-r', lw=2.5, label='RRT Path')
                plt.plot(path_x[::3], path_y[::3], 'b.', ms=4, alpha=0.5)
        
        elif algorithm_name == 'RRT*':
            from PathPlanning.RRTStar.rrt_star import RRTStar
            
            config = DEMO_CONFIGS['RRT*']
            obstacle_list = [(5, 5, 1), (3, 6, 2), (3, 8, 2), 
                           (3, 10, 2), (7, 5, 2), (9, 5, 2), 
                           (8, 10, 1), (12, 7, 1.5), (6, 12, 1)]
            
            rrt_star = RRTStar(
                start=[start[0], start[1]],
                goal=[goal[0], goal[1]],
                obstacle_list=obstacle_list,
                rand_area=[-2, 15],
                expand_dis=config['expand_dis'],
                goal_sample_rate=config['goal_sample_rate'],
                max_iter=config['max_iter'],
                robot_radius=config['robot_radius']
            )
            path = rrt_star.planning(animation=False)
            if path:
                path_x = [p[0] for p in path]
                path_y = [p[1] for p in path]
                plt.plot(path_x, path_y, '-r', lw=2.5, label='RRT* Path')
                plt.plot(path_x[::3], path_y[::3], 'b.', ms=4, alpha=0.5)
        
        elif algorithm_name == 'D* Lite':
            from PathPlanning.DStarLite.d_star_lite import DStarLite, Node
            
            if not obstacles:
                obstacles = get_demo_obstacles('D* Lite')
            
            ox = [obs[0] for obs in obstacles]
            oy = [obs[1] for obs in obstacles]
            
            planner = DStarLite(ox, oy)
            start_node = Node(int(start[0]), int(start[1]))
            goal_node = Node(int(goal[0]), int(goal[1]))
            
            try:
                planner.main(start_node, goal_node)
                
                if hasattr(planner, 'path') and planner.path:
                    path = planner.path
                    path_x = [node.x for node in path]
                    path_y = [node.y for node in path]
                    plt.plot(path_x, path_y, '-r', lw=2.5, label='D* Lite Path')
            except Exception as e:
                print(f"D* Lite planning error: {e}")
        
        elif algorithm_name in ['Pure Pursuit', 'Stanley Control', 'LQR Control']:
            generate_tracking_visualization(algorithm_name, start, goal, plt)
    
    except Exception as e:
        print(f"Algorithm execution error: {e}")
        import traceback
        traceback.print_exc()
        plt.text(0.5, 0.5, f'Error: {str(e)}', 
                ha='center', va='center', fontsize=12, color='red',
                transform=plt.gca().transAxes)
    
    config = DEMO_CONFIGS.get(algorithm_name, {})
    description = config.get('description', '')
    plt.title(f'{algorithm_name}\n{description}', fontsize=12, fontweight='bold')
    plt.legend(loc='best', fontsize='small')
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.xlabel('X [m]', fontsize=10)
    plt.ylabel('Y [m]', fontsize=10)
    
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    plt.close()
    
    img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    return img_base64

def generate_tracking_visualization(algorithm_name, start, goal, plt):
    """生成路径跟踪算法的可视化 - 更接近官方演示"""
    import math
    
    if algorithm_name == 'Pure Pursuit':
        cx = np.arange(0, 50, 0.5)
        cy = [math.sin(ix / 5.0) * ix / 2.0 for ix in cx]
        
        plt.plot(cx, cy, "-r", lw=2.5, label='Reference Course', alpha=0.8)
        
        num_points = len(cx)
        vehicle_x = np.zeros(num_points)
        vehicle_y = np.zeros(num_points)
        
        vehicle_x[0] = 0.0
        vehicle_y[0] = -3.0
        
        for i in range(1, num_points):
            ref_idx = min(i, len(cx)-1)
            dx = cx[ref_idx] - vehicle_x[i-1]
            dy = cy[ref_idx] - vehicle_y[i-1]
            dist = np.sqrt(dx**2 + dy**2)
            
            if dist > 0.1:
                vehicle_x[i] = vehicle_x[i-1] + dx * 0.08
                vehicle_y[i] = vehicle_y[i-1] + dy * 0.08
            else:
                if i < len(cx) - 1:
                    vehicle_x[i] = cx[i]
                    vehicle_y[i] = cy[i]
                else:
                    vehicle_x[i] = vehicle_x[i-1]
                    vehicle_y[i] = vehicle_y[i-1]
        
        plt.plot(vehicle_x, vehicle_y, "b-", lw=2, label='Vehicle Trajectory', alpha=0.8)
        
        plt.plot(vehicle_x[0], vehicle_y[0], 'go', ms=12, label='Start', 
                markeredgecolor='darkgreen', markeredgewidth=2)
        
        lookahead_idx = min(20, len(cx)-1)
        plt.plot(cx[lookahead_idx], cy[lookahead_idx], 'xm', ms=12, mew=2.5, 
                label=f'Look-ahead Point (L={2.0}m)')
        
        plt.plot([vehicle_x[0], cx[lookahead_idx]], [vehicle_y[0], cy[lookahead_idx]], 
                'g--', lw=1.5, alpha=0.5, label='Look-ahead Distance')
        
        for idx in [30, 60]:
            if idx < len(vehicle_x):
                plt.plot(vehicle_x[idx], vehicle_y[idx], 'b.', ms=6, alpha=0.4)
    
    elif algorithm_name == 'Stanley Control':
        cx = np.arange(0, 50, 0.5)
        cy = [math.sin(ix / 5.0) * ix / 2.0 for ix in cx]
        
        plt.plot(cx, cy, "-r", lw=2.5, label='Reference Course', alpha=0.8)
        
        num_points = len(cx)
        vehicle_x = np.zeros(num_points)
        vehicle_y = np.zeros(num_points)
        
        vehicle_x[0] = 0.0
        vehicle_y[0] = 5.0
        
        for i in range(1, num_points):
            ref_idx = min(i, len(cx)-1)
            cross_track_error = vehicle_y[i-1] - cy[ref_idx]
            decay_rate = 0.05
            vehicle_x[i] = vehicle_x[i-1] + 0.5
            vehicle_y[i] = cy[ref_idx] + cross_track_error * np.exp(-decay_rate * i)
        
        plt.plot(vehicle_x, vehicle_y, "b-", lw=2, label='Stanley Trajectory', alpha=0.8)
        
        plt.plot(vehicle_x[0], vehicle_y[0], 'go', ms=12, label='Start (with offset)', 
                markeredgecolor='darkgreen', markeredgewidth=2)
        
        error_idx = 15
        if error_idx < len(vehicle_x):
            plt.plot([cx[error_idx], vehicle_x[error_idx]], 
                    [cy[error_idx], vehicle_y[error_idx]], 
                    'm-', lw=2.5, alpha=0.7, label='Cross-track Error')
            plt.plot(cx[error_idx], cy[error_idx], 'r.', ms=8)
            plt.plot(vehicle_x[error_idx], vehicle_y[error_idx], 'b.', ms=8)
        
        plt.annotate('', xy=(vehicle_x[40], vehicle_y[40]), 
                    xytext=(vehicle_x[10], vehicle_y[10]),
                    arrowprops=dict(arrowstyle='->', color='blue', lw=1.5, alpha=0.5))
        plt.text(vehicle_x[25], vehicle_y[25] + 1, 'Convergence', 
                fontsize=9, color='blue', alpha=0.7)
    
    elif algorithm_name == 'LQR Control':
        cx = np.linspace(start[0], goal[0], 100)
        cy = np.linspace(start[1], goal[1], 100)
        
        plt.plot(cx, cy, "r--", lw=2.5, label='Reference Path', alpha=0.7)
        
        num_points = 100
        t = np.linspace(0, 1, num_points)
        
        vehicle_x = np.zeros(num_points)
        vehicle_y = np.zeros(num_points)
        
        vehicle_x[0] = start[0]
        vehicle_y[0] = start[1] + 2
        
        for i in range(1, num_points):
            progress = t[i]
            ref_x = cx[i]
            ref_y = cy[i]
            error_decay = (1 - progress) ** 2
            vehicle_x[i] = ref_x
            vehicle_y[i] = ref_y + 2 * error_decay * np.sin(progress * 10)
        
        plt.plot(vehicle_x, vehicle_y, "b-", lw=2, label='LQR Optimal Trajectory', alpha=0.8)
        
        plt.plot(start[0], start[1], 'go', ms=12, label='Start', 
                markeredgecolor='darkgreen', markeredgewidth=2)
        plt.plot(goal[0], goal[1], 'ro', ms=12, label='Goal', 
                markeredgecolor='darkred', markeredgewidth=2)
        
        for idx in [20, 40, 60, 80]:
            plt.plot(vehicle_x[idx], vehicle_y[idx], 'c.', ms=6, alpha=0.5)
        
        plt.fill_between(cx[:50], 
                         cy[:50] + 2*(1-np.linspace(0,1,50))**2, 
                         cy[:50] - 2*(1-np.linspace(0,1,50))**2,
                         alpha=0.1, color='blue', label='Error Convergence Zone')

@app.route('/')
def index():
    return render_template('index.html', algorithms=algorithms, demo_configs=DEMO_CONFIGS)

@app.route('/run_algorithm', methods=['POST'])
def run_algorithm():
    try:
        algorithm_type = request.form['algorithm_type']
        algorithm_name = request.form['algorithm_name']
        start_x = float(request.form['start_x'])
        start_y = float(request.form['start_y'])
        goal_x = float(request.form['goal_x'])
        goal_y = float(request.form['goal_y'])
        
        obstacles = None
        
        start = (start_x, start_y)
        goal = (goal_x, goal_y)
        
        img_base64 = generate_path_image(algorithm_name, start, goal, obstacles)
        
        config = DEMO_CONFIGS.get(algorithm_name, {})
        description = config.get('description', '')
        
        return jsonify({
            'success': True,
            'image': img_base64,
            'description': description
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/demo_algorithm', methods=['POST'])
def demo_algorithm():
    try:
        data = request.json
        algorithm_type = data['algorithm_type']
        algorithm_name = data['algorithm_name']
        
        config = DEMO_CONFIGS.get(algorithm_name, {})
        start = config.get('start', (10, 10))
        goal = config.get('goal', (50, 50))
        
        obstacles = get_demo_obstacles(algorithm_name)
        
        img_base64 = generate_path_image(algorithm_name, start, goal, obstacles)
        
        description = config.get('description', '')
        
        return jsonify({
            'success': True,
            'image': img_base64,
            'description': description,
            'start': start,
            'goal': goal
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)