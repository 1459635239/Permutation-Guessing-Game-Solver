import random
import math
import collections
import sys
import json
import os

class ProbSolver:
    def __init__(self, M=5):
        self.M = M
        self.digits = list(range(1, M + 1))
        self.history = [] 
        
        # Logits Matrix: M x M. Rows are positions 0..M-1. Cols are values 1..M (index 0..N-1).
        # Initialize with 0s (Logits).
        self.logits_matrix = [[0.0] * M for _ in range(M)]

    def _sinkhorn(self, logits, iterations=20, epsilon=1e-8):
        """
        Compute Sinkhorn normalization of exp(logits).
        Returns doubly stochastic probability matrix P.
        """
        # 1. Exponentiate to get non-negative weights
        # Shift logits for numerical stability? max_logit extraction usually safe.
        P = []
        for r in range(self.M):
            max_l = max(logits[r])
            row = [math.exp(x - max_l) for x in logits[r]]
            P.append(row)
            
        R = self.M
        C = self.M
        
        # 2. Iterative balancing
        for _ in range(iterations):
            # Row normalization
            for r in range(R):
                row_sum = sum(P[r])
                if row_sum > epsilon:
                    factor = 1.0 / row_sum
                    for c in range(C):
                        P[r][c] *= factor
            
            # Column normalization
            for c in range(C):
                col_sum = sum(P[r][c] for r in range(R))
                if col_sum > epsilon:
                    factor = 1.0 / col_sum
                    for r in range(R):
                        P[r][c] *= factor
                        
        return P

    def generate_sample_from_logits(self, logits):
        """
        Generate ONE sample using Sinkhorn sequential sampling on the given logits.
        """
        # Get Prob Matrix P
        P = self._sinkhorn(logits, iterations=10)
        
        perm = [0] * self.M
        rows = list(range(self.M)) 
        cols = list(range(self.M)) # Col indices 0..M-1 correspond to values 1..M
        
        for _ in range(self.M):
            # Extract submatrix probabilities for sequential sampling
            # Note: We can't just slice P because P needs to be re-normalized if we want strict sequential property.
            # But standard Sinkhorn extraction usually re-normalizes the sub-block or just samples.
            # To be robust, let's re-normalize the remaining sub-block probabilities.
            
            probs = []
            row_idx = rows[0]
            
            for c_idx in cols:
                probs.append(P[row_idx][c_idx])
            
            total = sum(probs)
            if total <= 0:
                probs = [1.0/len(probs)] * len(probs)
            else:
                probs = [p/total for p in probs]
                
            k = random.choices(range(len(probs)), weights=probs, k=1)[0]
            
            val_idx = cols[k] # 0..M-1
            actual_val = val_idx + 1
            
            perm[row_idx] = actual_val
            
            rows.pop(0)
            cols.pop(k)
            
        return tuple(perm)

    def train_model(self, steps=200, lr=2.0):
        """
        Train the logits matrix using the history constraints.
        Update Rule: theta[i][v] += lr * (target - actual)
        """
        if not self.history:
            return

        # Optimization Loop
        for _ in range(steps):
            # 1. Sample current guess X from P=Sinkhorn(theta)
            # In RL terms, this is checking where the model currently points
            X = self.generate_sample_from_logits(self.logits_matrix)
            
            # 2. Calculate gradients for each constraint
            # We treat the history items as a batch (or iterate them)
            # Accumulate updates? Or SGD? SGD (per item) adds noise, Batch is smoother.
            # User sample logic implies per-constraint update.
            
            # Shuffle history for SGD effect?
            batch = list(self.history)
            random.shuffle(batch)
            
            for h in batch:
                target_G = h['guess']
                target_k = h['feedback']
                
                # Check what our sample X achieves against this constraint G
                current_k = self.calculate_feedback(X, target_G)
                
                diff = target_k - current_k
                
                # Update logits corresponding to G
                # If diff > 0 (Under-matched): Increase logits for G's positions
                # If diff < 0 (Over-matched): Decrease logits for G's positions
                if diff != 0:
                    update_val = lr * diff
                    for i in range(self.M):
                        v_idx = target_G[i] - 1 # Value 1..N -> Index 0..N-1
                        self.logits_matrix[i][v_idx] += update_val

    def find_best_guess(self):
        """
        Merged Sample-and-Train Loop.
        1. Generate sample.
        2. Check consistency.
        3. If valid, return.
        4. If invalid, use the violations to update logits (Train) and retry.
        """
        max_attempts = 2000 # Increased attempts as we are learning online
        lr = 0.5 
        
        for i in range(max_attempts):
            guess = self.generate_sample_from_logits(self.logits_matrix)
            
            violations = []
            consistent = True
            
            # Verify against ALL history
            for h in self.history:
                target_G = h['guess']
                target_k = h['feedback']
                current_k = self.calculate_feedback(guess, target_G)
                
                if current_k != target_k:
                    consistent = False
                    violations.append((target_G, target_k, current_k))
            
            if consistent:
                return guess, 0.0, []
            
            # Train on the specific failures of this sample
            # This pushes the model away from generating similar inconsistent samples
            for target_G, target_k, current_k in violations:
                diff = target_k - current_k
                update_val = lr * diff
                
                for r in range(self.M):
                    v_idx = target_G[r] - 1
                    self.logits_matrix[r][v_idx] += update_val
                    
        print(f"[ProbSolver] Warning: No consistent guess found after {max_attempts} learning steps. Returning random sample.")
        return guess, 0.0, []

    def is_consistent(self, candidate, history):
        for h in history:
            if self.calculate_feedback(h['guess'], candidate) != h['feedback']:
                return False
        return True

    def calculate_feedback(self, guess, actual):
        return sum(1 for g, a in zip(guess, actual) if g == a)

    def filter_candidates(self, guess, feedback):
        self.history.append({'guess': guess, 'feedback': feedback})
        # Note: We do NOT update matrix here eagerly. We train it lazily before guessing.
        # This prevents "locking in" a bad update.

def format_guess(guess):
    return " ".join(map(str, guess))

def main():
    state_file = 'prob_solver_state.json'
    
    if len(sys.argv) > 1 and sys.argv[1] == '--init':
        try:
            M = int(sys.argv[2])
        except:
            M = 5
        solver = ProbSolver(M)
        # We save the logits now
        state = {'M': M, 'logits': solver.logits_matrix, 'history': []}
        with open(state_file, 'w') as f:
            json.dump(state, f)
        print(f"Initialized ProbSolver M={M}")
        
    elif len(sys.argv) > 1 and sys.argv[1] == '--feedback':
        if not os.path.exists(state_file):
            return
        with open(state_file, 'r') as f:
            state = json.load(f)
        
        solver = ProbSolver(state['M'])
        solver.logits_matrix = state.get('logits', [[0.0]*state['M'] for _ in range(state['M'])])
        solver.history = state.get('history', [])
        
        fb = int(sys.argv[2])
        guess_str = sys.argv[3]
        last_guess = tuple(map(int, guess_str.split()))
        
        solver.filter_candidates(last_guess, fb)
        
        # Save
        state['logits'] = solver.logits_matrix
        state['history'] = solver.history
        with open(state_file, 'w') as f:
            json.dump(state, f)
        print("Updated history.")
    
    else:
        if not os.path.exists(state_file):
            return
        with open(state_file, 'r') as f:
            state = json.load(f)
        solver = ProbSolver(state['M'])
        solver.logits_matrix = state.get('logits', [[0.0]*state['M'] for _ in range(state['M'])])
        solver.history = state.get('history', [])
        
        guess, _, _ = solver.find_best_guess()
        
        # Save trained logits for inspection (though we retrain next time anyway)
        state['logits'] = solver.logits_matrix
        with open(state_file, 'w') as f:
            json.dump(state, f)
            
        print(f"GUESS: {format_guess(guess)}")

if __name__ == "__main__":
    main()
