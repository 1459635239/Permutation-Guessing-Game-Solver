import random

class LogicalSolver:
    def __init__(self, M=5):
        self.M = M
        # AutoPlayer 需要这个属性来决定是否打印详细的熵信息
        # 'implicit' 表示我们不维护全量的 candidate 列表，而是动态生成
        self.mode = 'implicit' 
        
        # 核心状态：possible[row][val_index]
        # row: 0..M-1
        # val_index: 0..M-1 (对应数值 1..M)
        self.possible = [[True] * M for _ in range(M)]
        
        # 已确定的答案 (1-based), 未确定为 None
        self.fixed = [None] * M
        self.fixed_num = 0
        
        # 当前正在攻克的位置指针
        self.current_focus_index = 0

    def calculate_feedback(self, guess, secret):
        """AutoPlayer 必须的方法：计算匹配数"""
        return sum(1 for g, s in zip(guess, secret) if g == s)

    def find_best_guess(self):
        """
        AutoPlayer 必须的方法。
        返回: (guess_tuple, expected_entropy, outcomes_list)
        由于是确定性逻辑，entropy 和 outcomes 我们返回默认占位符。
        """
        # 1. 检查是否已经完全解出
        if self.fixed_num == self.M:
            return tuple(self.fixed), 0.0, []

        # 2. 确保 focus 指针指向第一个未知位置
        while self.current_focus_index < self.M and self.fixed[self.current_focus_index] is not None:
            self.current_focus_index += 1
            
        target_pos = self.current_focus_index
        
        # 3. 获取当前位置的候选值
        candidates = self._get_candidates(target_pos)
        if not candidates:
            # 理论上不应发生，除非无解
            print(f"[LogicalSolver] Error: No candidates for pos {target_pos}")
            return tuple(range(1, self.M+1)), 0.0, []

        # 4. 构造猜测： [固定值] + [测试值] + [随机值]
        guess = [0] * self.M
        used_values = set()

        test_val = random.choice(candidates)
        used_values.add(test_val)
        
        # Add already fixed values to used set
        for v in self.fixed:
            if v is not None:
                used_values.add(v)
                
        pool = [v for v in range(1, self.M + 1) if v not in used_values]
        random.shuffle(pool)
        pool_idx = 0
        # 4.1 填入Fixed数值
        for i in range(self.M):
            if self.fixed[i] is not None:
                val = self.fixed[i]
                guess[i] = val
            elif i == target_pos:
                guess[i] = test_val
            else:
                guess[i] = pool[pool_idx]
                pool_idx += 1
        return tuple(guess), 0.0, []

    def filter_candidates(self, guess, matches):
        """
        AutoPlayer 必须的方法：根据反馈更新状态。
        核心逻辑：利用基准匹配数进行强力剪枝。
        """
        # 1. 计算基准匹配 (Baseline Matches)
        # 即：我们已经锁定的前缀贡献了多少匹配？
        baseline = self.fixed_num

        # 逻辑判断：
        # 如果 总匹配数 == 基准匹配数
        # 意味着：除了前缀是对的，后面所有的猜测（包括测试位和随机后缀）全都是错的！
        if matches == baseline:
            for i in range(self.M):
                if self.fixed[i] is None:
                    self._mark_impossible(i, guess[i])

        # 2. 每次更新后，检查是否有“唯一候选” (Naked Single)
        self._propagate_constraints()

    # --- 内部辅助方法 ---
    def _get_candidates(self, row):
        return [c + 1 for c in range(self.M) if self.possible[row][c]]

    def _mark_impossible(self, row, val):
        v_idx = val - 1
        self.possible[row][v_idx] = False

    def _mark_fixed(self, row, val):
        if self.fixed[row] == val:
            return
        
        self.fixed[row] = val
        v_idx = val - 1
        
        # 行排他：该行其他数不可能
        for c in range(self.M):
            if c != v_idx:
                self.possible[row][c] = False
        
        # 列排他：该数值在其他行不可能
        for r in range(self.M):
            if r != row:
                self.possible[r][v_idx] = False

    def _propagate_constraints(self):
        """
        循环检查：
        1. 某行只剩一个可能 -> 锁定
        """
        while True:
            changed = False
            for r in range(self.M):
                if self.fixed[r] is None:
                    cands = self._get_candidates(r)
                    if len(cands) == 1:
                        val = cands[0]
                        self._mark_fixed(r, val)
                        self.fixed_num += 1
                        changed = True
            if not changed:
                break