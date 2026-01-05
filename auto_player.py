import sys
import random
import math
import time

# ==========================================
# 导入各个 Solver
# 请确保 logical_solver.py, prob_solver.py, entropy_solver.py 
# 和本文件在同一目录下
# ==========================================

try:
    from logical_solver import LogicalSolver
except ImportError:
    LogicalSolver = None

try:
    from prob_solver import ProbSolver
except ImportError:
    ProbSolver = None

try:
    from entropy_solver import EntropySolver
except ImportError:
    EntropySolver = None

# ==========================================
# 辅助函数
# ==========================================

def format_guess(guess):
    """将元组或列表格式化为字符串，如 (1, 2, 3) -> '1 2 3'"""
    return " ".join(map(str, guess))

def calculate_feedback(guess, secret):
    """计算猜测和秘密之间的匹配数 (位置和数值都相同)"""
    return sum(1 for g, s in zip(guess, secret) if g == s)

# ==========================================
# AutoPlayer 主类
# ==========================================

class AutoPlayer:
    def __init__(self, M=5, solver_type='logic'):
        self.M = M
        self.solver_type = solver_type
        self.digits = list(range(1, M + 1))
        
        # 1. 生成秘密排列 (答案)
        self.secret = tuple(random.sample(self.digits, M))
        
        # 2. 初始化对应的 Solver
        print(f"\n[AutoPlayer] Initializing Game (M={M})...")
        
        if solver_type == 'logic':
            if LogicalSolver is None:
                raise ImportError("Missing 'logical_solver.py'. Cannot run logic mode.")
            print("[AutoPlayer] Mode: LogicalSolver (Step-by-Step Logic + Pruning)")
            self.solver = LogicalSolver(M)
            
        elif solver_type == 'prob':
            if ProbSolver is None:
                raise ImportError("Missing 'prob_solver.py'. Cannot run prob mode.")
            print("[AutoPlayer] Mode: ProbSolver (Sinkhorn Matrix + Gradient Descent)")
            self.solver = ProbSolver(M)
            
        elif solver_type == 'entropy':
            if EntropySolver is None:
                raise ImportError("Missing 'entropy_solver.py'. Cannot run entropy mode.")
            print("[AutoPlayer] Mode: EntropySolver (Full Permutation List + Max Entropy)")
            self.solver = EntropySolver(M)
            
        else:
            raise ValueError(f"Unknown solver type: {solver_type}")

        self.guesses = 0
        self.start_time = time.time()

    def play(self):
        print(f"Secret Permutation (Hidden): {format_guess(self.secret)}")
        print("=" * 60)
        
        while True:
            self.guesses += 1
            print(f"\n--- Round {self.guesses} ---")
            
            # --- 1. 获取 Solver 的最佳猜测 ---
            # 为了兼容性，所有的 Solver 的 find_best_guess 都应返回 (guess, entropy, outcomes)
            # 对于 Logic 和 Prob Solver，entropy 和 outcomes 可以是 0 和 []
            try:
                guess, exp_entropy, outcomes = self.solver.find_best_guess()
            except Exception as e:
                print(f"Error calling solver: {e}")
                break

            if guess is None:
                print("Error: Solver gave up (returned None).")
                break

            # --- 2. 打印猜测信息 ---
            print(f"Best Guess: {format_guess(guess)}")
            
            # 如果 Solver 返回了预测详情（通常是 EntropySolver），打印表格
            if outcomes and len(outcomes) > 0:
                print(f"Expected Entropy: {exp_entropy:.4f} bits")
                print("\nPredicted Outcomes (Top 5):")
                print(f"{'Matches':<10} | {'Prob':<10} | {'New Count':<10} | {'Info Gain'}")
                print("-" * 55)
                # 只打印前5个可能的结果以节省屏幕空间
                for out in outcomes[:5]:
                    p = out.get('probability', 0)
                    nc = out.get('new_candidate_count', 0)
                    ie = out.get('outcome_entropy', 0)
                    fb = out.get('feedback', '?')
                    print(f"{fb:<10} | {p:.4f}     | {nc:<10} | {ie:.4f}")
                if len(outcomes) > 5:
                    print("... (others omitted)")
            
            # --- 3. 计算实际反馈 (Oracle) ---
            actual_matches = calculate_feedback(guess, self.secret)
            print(f"\n>> Actual Feedback: {actual_matches} matches")
            
            # --- 4. 判断胜负 ---
            if guess == self.secret or actual_matches == self.M:
                end_time = time.time()
                duration = end_time - self.start_time
                print("=" * 60)
                print(f"SUCCESS! Found {format_guess(self.secret)}")
                print(f"Total Guesses: {self.guesses}")
                print(f"Time Elapsed:  {duration:.2f} seconds")
                print("=" * 60)
                break
            
            # --- 5. 将反馈回传给 Solver ---
            # Solver 根据这个反馈更新内部状态（剪枝、更新矩阵等）
            self.solver.filter_candidates(guess, actual_matches)
            
            # 安全检查：防止死循环
            if self.guesses > 1000000:
                print("Failure: Exceeded maximum guess limit.")
                break

if __name__ == "__main__":
    # 默认配置
    M = 5
    solver_mode = 'logic' # 默认使用最新的逻辑求解器
    
    # 简单的命令行参数解析
    args = sys.argv[1:]
    
    if '--prob' in args:
        solver_mode = 'prob'
        args.remove('--prob')
    elif '--entropy' in args:
        solver_mode = 'entropy'
        args.remove('--entropy')
    elif '--logic' in args:
        solver_mode = 'logic'
        args.remove('--logic')
        
    # 如果还有参数，尝试解析为 M
    if args:
        try:
            M = int(args[0])
        except ValueError:
            print(f"Invalid M value: {args[0]}, using default 5")

    # 运行
    try:
        player = AutoPlayer(M, solver_type=solver_mode)
        player.play()
    except ImportError as e:
        print(f"\nCritical Error: {e}")
        print("Please ensure you have the corresponding solver file:")
        print("  --logic   -> logical_solver.py")
        print("  --prob    -> prob_solver.py")
        print("  --entropy -> entropy_solver.py")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")