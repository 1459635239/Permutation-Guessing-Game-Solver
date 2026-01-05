import itertools
import math
import collections
import json
import os
import sys
import random

class EntropySolver:
    def __init__(self, M=5):
        self.M = M
        self.digits = list(range(1, M + 1))
        # For M > 10, do not generate all permutations in memory.
        # We use 'implicit' mode which relies on sampling.
        # M=8 is 40k, M=9 is 362k, M=10 is 3.6M. M=10 is borderline but manageable.
        # Let's set the cutoff at M > 8 for safety/speed.
        if M <= 8:
            self.mode = 'memory'
            # Generate all permutations as tuples (immutable for dict keys)
            self.all_permutations = list(itertools.permutations(self.digits))
            self.candidates = self.all_permutations[:]
        else:
            self.mode = 'implicit'
            self.candidates = None 
            self.history = [] 
            self.current_sample = [] 
            self.last_guess_was_random = False # Flag for matrix update logic
            # Probability Matrix: M x (M+1). Rows are positions 0..M-1. Cols are values 1..M.
            # Initialize with uniform probability 1/M.
            # Using M+1 columns so we can index by value 1..M directly. Col 0 is unused.
            initial_prob = 1.0 / M
            self.probability_matrix = [[initial_prob] * (M + 1) for _ in range(M)]

    def update_probability_matrix(self, guess, feedback):
        """
        Update the probability matrix based on the guess and feedback.
        Heuristic Update:
        - If feedback is K, Probability that guess[i] is correct is roughly K/M.
        - Probability that guess[i] is NOT correct is roughly (M-K)/M.
        """
        # Avoid division by zero if M=1 (trivial)
        if self.M <= 1: 
            return

        prob_correct = feedback / self.M
        prob_incorrect = (1.0 - prob_correct)
        
        # User Rule: "If feedback=2, prob(pos_i=val) becomes 2/5".
        # "other elements prob becomes 3/5 * 1/(M-1)".
        # And then Multiply with old and Normalize.
        
        updates = [] # Store row updates to apply them
        
        for i in range(self.M):
            val_guessed = guess[i]
            
            # Construct the Update Vector/Likelihood for this position
            likelihood = [0.0] * (self.M + 1)
            
            for v in range(1, self.M + 1):
                if v == val_guessed:
                    likelihood[v] = prob_correct
                else:
                    likelihood[v] = prob_incorrect / (self.M - 1)
            
            updates.append(likelihood)
            
        # Apply updates
        for i in range(self.M):
            row = self.probability_matrix[i]
            likelihood = updates[i]
            
            # Multiply
            new_row = [0.0] * (self.M + 1)
            total_prob = 0.0
            for v in range(1, self.M + 1):
                new_row[v] = row[v] * likelihood[v]
                total_prob += new_row[v]
            
            # Normalize
            if total_prob > 0:
                for v in range(1, self.M + 1):
                    self.probability_matrix[i][v] = new_row[v] / total_prob
            else:
                assert False, "Warning: Total probability is zero. Resetting row."
                # Should not happen unless inconsistent, reset to uniform?
                for v in range(1, self.M + 1):
                    self.probability_matrix[i][v] = 1.0 / self.M 


    def calculate_feedback(self, guess, actual):
        """
        Count how many numbers are in the correct position.
        """
        return sum(1 for g, a in zip(guess, actual) if g == a)

    def is_consistent(self, candidate, history):
        for h in history:
            if self.calculate_feedback(h['guess'], candidate) != h['feedback']:
                return False
        return True
        
    def _optimize_candidate(self, start_candidate):
        """
        Try to transform start_candidate into a consistent one using Hill Climbing.
        Returns (True, list_of_valid) or (False, failed_tuple).
        """
        found_candidates = set()
        
        # Strategy: If we find one valid candidate, we try to "milk" this seed 
        # by restarting the search from it multiple times to find others.
        max_attempts = 1
        attempt = 0
        
        # Track the last failed state just in case we never succeed
        last_failed = None
        
        while attempt < max_attempts:
            attempt += 1
            
            # Reset current for this attempt
            current = list(start_candidate)
            
            # If this is a restart (attempt > 1), maybe perturb start slightly?
            # Or just rely on random choices in HC loop. 
            # HC decisions are random (random pair swaps), so just restarting is enough.
            
            # --- Hill Climbing Core ---
            max_steps = 20  # Reduced from 100 for speed
            success_here = False
            
            # Check Initial Energy
            energy = 0
            for h in self.history:
                f = self.calculate_feedback(h['guess'], current)
                energy += abs(f - h['feedback'])
            
            if energy == 0:
                success_here = True
            
            # Track Average Energy for Geometric Distribution
            total_energy_sum = energy
            step_count = 1
            
            if not success_here:
                for _ in range(max_steps):
                    current_backup = list(current)
                    self._perform_geometric_perturbation(current, total_energy_sum, step_count)
                    
                    new_energy = 0
                    for h in self.history:
                        f = self.calculate_feedback(h['guess'], current)
                        new_energy += abs(f - h['feedback'])
                    
                    if new_energy == 0:
                        success_here = True
                        break
                    
                    if new_energy <= energy:
                        energy = new_energy
                        # Update Avg Tracking
                        total_energy_sum += energy
                        step_count += 1
                    else:
                        # Revert
                        current = current_backup
                        total_energy_sum += energy
                        step_count += 1
            
            if not success_here:
                last_failed = tuple(current)
                continue # Try next attempt (if any)
            
            # --- Success! Harvest ---
            # 1. Extend max_attempts if this was the first success
            if max_attempts == 1:
                max_attempts = 5 # Milk it!
                
            # 2. Add found
            found_candidates.add(tuple(current))
            
            # 3. Explore Neighborhood (Crawling)
            explore_steps = 10 # Reduced from 50 for speed
            temp_curr = list(current)
            
            # Inherit stats from the search? 
            # We are at energy 0.
            # If we want independence, reset stats. 
            # But "same modification" implies keeping the logic context.
            # Let's keep the running stats to be safe, or just start fresh for exploration?
            # Since exploration starts at 0, p will start at 1.0 (single swaps), which is good.
            # Let's use the local loop variables.
            
            for _ in range(explore_steps):
                temp_backup = list(temp_curr)
                self._perform_geometric_perturbation(temp_curr, total_energy_sum, step_count)
                
                valid = True
                for h in self.history:
                    if self.calculate_feedback(h['guess'], temp_curr) != h['feedback']:
                        valid = False
                        break
                
                if valid:
                    found_candidates.add(tuple(temp_curr))
                    # Check Energy - always 0 for valid
                    # Update stats for geometric distribution
                    total_energy_sum += 0
                    step_count += 1
                else:
                    # Revert
                    temp_curr = list(temp_backup)
                    total_energy_sum += 0 # Still at energy 0 state
                    step_count += 1

        if found_candidates:
            return True, list(found_candidates)
        else:
            return False, tuple(start_candidate)

    def _perform_geometric_perturbation(self, current, total_energy, step_count):
        """
        Apply random swaps to 'current' (in-place).
        The number of swaps follows a Geometric distribution based on inverse avg energy.
        Returns the number of swaps performed (so caller can revert if needed, 
        though caller usually backs up the whole list).
        """
        # Calculate p for Geometric Distribution
        time_averaged_total_energy = total_energy / step_count if step_count > 0 else 0
        history_len = len(self.history) if self.history else 1
        
        # Normalize by history length/constraints
        normalized_avg_energy = time_averaged_total_energy / history_len
        
        if normalized_avg_energy > 0:
            p = 1.0 / normalized_avg_energy
        else:
            p = 1.0
            
        # Sample M (number of swaps) from Geometric(p)
        num_swaps = 1
        while random.random() > p:
            num_swaps += 1
            if num_swaps > self.M: 
                break

        for _ in range(num_swaps):
            idx1, idx2 = random.sample(range(self.M), 2)
            current[idx1], current[idx2] = current[idx2], current[idx1]
            
        return num_swaps

    def _generate_probabilistic_seed(self, reference_samples, perturbation=0.1):
        """
        Generate a seed permutation based on the positional probability of elements.
        Uses positive reinforcement from reference_samples.
        """
        if not reference_samples:
            p = list(self.digits)
            random.shuffle(p)
            return tuple(p)

        # 1. Calculate Positional Counts for Success
        counts = [collections.defaultdict(int) for _ in range(self.M)]
        if reference_samples:
            for s in reference_samples:
                for i, val in enumerate(s):
                    counts[i][val] += 1
        
        sample_size = len(reference_samples) if reference_samples else 1
        
        # 2. Construct Permutation
        perm = [0] * self.M
        available = set(self.digits)
        indices = list(range(self.M))
        random.shuffle(indices)
        
        for i in indices:
            weights = []
            candidates = list(available)
            
            for v in candidates:
                # Weight Calculation:
                # Base: Frequency in Success Samples
                # Smoothing: Perturbation
                
                freq = counts[i][v]
                
                # Formula: (Freq/Size) + Noise
                pos_score = freq / sample_size
                
                score = pos_score + perturbation
                
                weights.append(score)
            
            # Weighted random choice
            chosen = random.choices(candidates, weights=weights, k=1)[0]
            perm[i] = chosen
            available.remove(chosen)
            
        return tuple(perm)

    def _sinkhorn_balance(self, matrix, iterations=20, epsilon=1e-8):
        """
        Perform Sinkhorn-Knopp algorithm to approximate a doubly stochastic matrix.
        matrix: A square 2D list (or numpy-like) of non-negative floats.
        Returns a new matrix that is roughly doubly stochastic.
        """
        # Deep copy to avoid modifying original
        R = len(matrix)
        C = len(matrix[0])
        M = [row[:] for row in matrix]
        
        for _ in range(iterations):
            # Row normalization
            for r in range(R):
                row_sum = sum(M[r])
                if row_sum > epsilon:
                    factor = 1.0 / row_sum
                    for c in range(C):
                        M[r][c] *= factor
            
            # Column normalization
            for c in range(C):
                col_sum = sum(M[r][c] for r in range(R))
                if col_sum > epsilon:
                    factor = 1.0 / col_sum
                    for r in range(R):
                        M[r][c] *= factor
                        
        return M

    def _generate_probabilistic_seed_with_history(self, strategy='entropy'):
        """
        Generate a random permutation based on the self.probability_matrix.
        Uses sampling without replacement.
        strategy: 'random', 'entropy', or 'sinkhorn'.
        """
        if strategy == 'sinkhorn':
            # 1. Extract the current M x M weight matrix (ignore col 0)
            W = []
            for r in range(self.M):
                W.append(self.probability_matrix[r][1:])
                
            perm = [0] * self.M
            rows = list(range(self.M)) # Actual position indices
            cols = list(range(self.M)) # Actual value indices (0..M-1 representing 1..M)
            
            # Sequential Sampling
            for _ in range(self.M):
                # Construct Submatrix from W for remaining rows/cols
                # We map current submatrix indices back to W indices
                sub_W = []
                for r_idx in rows:
                    sub_row = []
                    for c_idx in cols:
                        sub_row.append(W[r_idx][c_idx])
                    sub_W.append(sub_row)
                
                # Sinkhorn Balance this submatrix
                S = self._sinkhorn_balance(sub_W, iterations=10)
                
                # We always fill the 'first' available position in our list (rows[0])
                # to keep it simple. (Could also Sort by entropy here!)
                # Let's stick to sequential for Sinkhorn as described.
                
                # Probability distribution for rows[0] is S[0]
                probs = S[0]
                
                # Normalize just in case
                total = sum(probs)
                if total <= 0:
                    probs = [1.0/len(probs)] * len(probs)
                else:
                    probs = [p/total for p in probs]
                    
                # Sample
                k = random.choices(range(len(probs)), weights=probs, k=1)[0]
                
                # k corresponds to cols[k]
                val_idx = cols[k]
                actual_val = val_idx + 1 # 1-based value
                pos_idx = rows[0]
                
                perm[pos_idx] = actual_val
                
                # "Delete" row and col
                rows.pop(0) # We filled the first available row
                cols.pop(k) # We used the k-th available column
                
            return tuple(perm)

        perm = [0] * self.M
        available = set(self.digits)
        indices = list(range(self.M))
        
        if strategy == 'entropy':
            # Calculate entropy for each position
            position_entropy = []
            for i in indices:
                # Get probabilities for this position (ignore index 0)
                probs = self.probability_matrix[i][1:]
                # Normalize just in case, though they should be
                total = sum(probs)
                if total > 0:
                    probs = [p/total for p in probs]
                
                ent = 0
                for p in probs:
                    if p > 0:
                        ent -= p * math.log2(p)
                position_entropy.append((ent, i))
            
            # Sort indices by entropy (ascending) -> Fill most confident first
            position_entropy.sort(key=lambda x: x[0])
            indices = [x[1] for x in position_entropy]
        else:
            # Random order
            random.shuffle(indices)
        
        # Temp copy of matrix to modify (re-normalize) as we pick
        # Actually, we just need to mask used columns.
        
        for i in indices:
            # Current weights for this position from matrix
            weights = []
            candidates = list(available)
            
            for val in candidates:
                w = self.probability_matrix[i][val]
                weights.append(w)
            
            # Normalize weights for random.choices (not strictly needed, but good for stability)
            total_w = sum(weights)
            if total_w > 0:
                weights = [w / total_w for w in weights]
            else:
                weights = [1.0 / len(weights)] * len(weights)
                
            # Pick one
            chosen = random.choices(candidates, weights=weights, k=1)[0]
            perm[i] = chosen
            available.remove(chosen)
            
        return tuple(perm)


    def generate_consistent_sample(self, size=100):
        """
        Generate a random sample of consistent candidates.
        Uses previous sample as seeds and Probabilistic Seeding for new seeds.
        """
        samples = set()
        
        # Optimization 1: First Round - Completely Random
        if not self.history:
            while len(samples) < size:
                current = list(self.digits)
                random.shuffle(current)
                samples.add(tuple(current))
            self.current_sample = list(samples)
            return list(samples)

        # Optimization 2: Reuse previous sample (as seeds)
        if self.current_sample:
            # We shuffle the previous sample to avoid bias order
            seeds = list(self.current_sample)
            random.shuffle(seeds)
            
            for seed in seeds:
                if len(samples) >= size:
                    break
                
                success, res_obj = self._optimize_candidate(seed)
                if success:
                    # res_obj is a list
                    for r in res_obj:
                        samples.add(r)

        # Optimization 3: Fill the rest with Probabilistic Seeding
        # We use the candidates we JUST found (in `samples`) to guide the search for more.
        attempts = 0
        newly_found_count = 0
        
        # Hard Limit on attempts to prevent infinite hanging
        # Reduced from 20000 to 1000 for user request (speed)
        limit = 1000 
        
        while len(samples) < size and attempts < limit:
            attempts += 1
            
            # If we have enough "new" samples, use them to learn the distribution
            # Otherwise random.
            if len(samples) >= 10:
                # Use current valid samples to generate smart seeds (using cluster analysis of current batch)
                start_tuple = self._generate_probabilistic_seed(list(samples), perturbation=0.2)
            elif self.history:
                 # Use global history probability matrix
                 # Use Sinkhorn for better global consistency, or entropy for confidence?
                 # User requested Sinkhorn logic. Let's use it as default for history-based generation
                 # or mix it up.
                 # Let's use 'sinkhorn' if we have enough history to make it meaningful, 
                 # otherwise 'entropy'. Actually Sinkhorn is robust.
                 start_tuple = self._generate_probabilistic_seed_with_history(strategy='sinkhorn')
            else:
                 # First round uniform random
                 p = list(self.digits)
                 random.shuffle(p)
                 start_tuple = tuple(p)
            
            success, res_obj = self._optimize_candidate(start_tuple)
            if success:
                # res_obj is a list of consistent candidates
                found_new = False
                for r in res_obj:
                    if r not in samples:
                        newly_found_count += 1
                        found_new = True
                    samples.add(r)
                
                # Dynamic Timeout / "Good Enough" Check
                # If we are struggling, relax the requirement for 500 samples.
                
                # 1. If we have a decent number (50) and have tried many times (5000)
                if len(samples) >= 50 and attempts > 5000:
                    self.current_sample = list(samples)
                    return list(samples)
                
                # 2. Panic Mode (Extreme sparsity)
                if attempts > 3000:
                    prob = newly_found_count / attempts # Note: newly_found_count might grow faster now
                    # If success rate < 1/1000, stop early with whatever we have
                    if prob < 0.001 and len(samples) > 0:
                        self.current_sample = list(samples)
                        return list(samples)

            else:
                pass # Failed attempt
        
        self.current_sample = list(samples)
        return list(samples)

    def get_distribution_and_expected_entropy(self, guess, current_candidates):
        """
        For a given guess, calculate the probability of each feedback outcome
        and the expected entropy of the remaining candidate set.
        current_candidates: A list of actual candidates (Memory Mode) or a Sample (Implicit Mode).
        """
        feedback_counts = collections.defaultdict(int)
        
        for candidate in current_candidates:
            fb = self.calculate_feedback(guess, candidate)
            feedback_counts[fb] += 1
            
        total_candidates = len(current_candidates)
        outcomes = []
        expected_entropy = 0.0
        
        for fb, count in feedback_counts.items():
            prob = count / total_candidates
            if count > 0:
                outcome_entropy = math.log2(count)
            else:
                outcome_entropy = 0
                
            expected_entropy += prob * outcome_entropy
            outcomes.append({
                'feedback': fb,
                'probability': prob,
                'new_candidate_count': count,
                'outcome_entropy': outcome_entropy
            })
            
        outcomes.sort(key=lambda x: x['feedback'])
        return expected_entropy, outcomes

    def find_best_guess(self):
        """
        Find the guess that minimizes the expected entropy.
        """
        # --- Memory Mode ---
        if self.mode == 'memory':
            total_perms = len(self.all_permutations)
            total_candidates = len(self.candidates)

            # Shortcut: First Move (Symmetry)
            if total_candidates == total_perms:
                first_guess = tuple(self.digits)
                exp_ent, outcomes = self.get_distribution_and_expected_entropy(first_guess, self.candidates)
                return first_guess, exp_ent, outcomes

            best_guess = None
            min_expected_entropy = float('inf')
            best_outcomes = []
            
            # Sampling Search Space for checks
            MAX_GUESSABLE = 400
            guess_pool = []
            
            if len(self.candidates) <= MAX_GUESSABLE:
                guess_pool.extend(self.candidates)
                remaining = MAX_GUESSABLE - len(self.candidates)
                if remaining > 0 and total_perms > len(self.candidates):
                     # Fix: Ensure we don't sample more than available population
                     count_to_sample = min(remaining, total_perms)
                     guess_pool.extend(random.sample(self.all_permutations, count_to_sample))
            else:
                guess_pool.extend(random.sample(self.candidates, MAX_GUESSABLE))
            
            guess_pool = list(set(guess_pool))
            #print("candidates: ", self.candidates)
            for guess in guess_pool:
                exp_ent, outcomes = self.get_distribution_and_expected_entropy(guess, self.candidates)
                #print("guess: ", guess, "exp_ent: ", exp_ent, "outcomes: ", outcomes)
                # Comparison Logic with Tie-Breaking
                is_better = False
                if exp_ent < min_expected_entropy - 1e-9:
                    is_better = True
                elif abs(exp_ent - min_expected_entropy) < 1e-9:
                    # Tie: Compare Max Feedback
                    max_fb_new = max(o['feedback'] for o in outcomes) if outcomes else -1
                    max_fb_curr = max(o['feedback'] for o in best_outcomes) if best_outcomes else -1
                    
                    if max_fb_new > max_fb_curr:
                         is_better = True

                if is_better:
                    min_expected_entropy = exp_ent
                    best_guess = guess
                    best_outcomes = outcomes
            
            return best_guess, min_expected_entropy, best_outcomes

        # --- Implicit Mode ---
        else:
            # 0. Initial Random Phase
            # Optimization: First M/2 guesses are random to gather entropy fast
            if len(self.history) < self.M//2:
                print(f"Initial Random Phase ({len(self.history) + 1}/{self.M//2}).")
                p = list(self.digits)
                random.shuffle(p)
                self.last_guess_was_random = True
                return tuple(p), 0.0, []

            # 1. First move shortcut
            if not self.history:
                first_guess = tuple(self.digits)
                # For implicit, we can't easily calculate exact entropy without sample.
                # Generate a dummy sample to show stats? Or just return.
                # Let's generate a quick sample.
                sample = self.generate_consistent_sample(100)
                exp_ent, outcomes = self.get_distribution_and_expected_entropy(first_guess, sample)
                return first_guess, exp_ent, outcomes

            # 2. Generate Sample
            sample_candidates = None
            times = 0
            while not sample_candidates:
                if times > 0:
                    if random.random() < 0.5:
                        print(f"Attempting Random Probe.")
                        p = list(self.digits)
                        random.shuffle(p)
                        self.last_guess_was_random = True
                        # Return immediately with dummy stats
                        return tuple(p), 0.0, []
                    print(f"Struggling to generate sample... ({times})")
                sample_candidates = self.generate_consistent_sample(size=100)
                times += 1
            
            self.last_guess_was_random = False

            # 3. Choose Guess Pool
            # Best guesses usually are consistent candidates, or split the space well.
            guess_pool = sample_candidates[:]
            # Add some random mutations
            for _ in range(50):
                g = list(sample_candidates[random.randint(0, len(sample_candidates)-1)])
                # swap two
                i, j = random.sample(range(self.M), 2)
                g[i], g[j] = g[j], g[i]
                guess_pool.append(tuple(g))
            
            guess_pool = list(set(guess_pool))
            
            # If pool is empty (e.g. all samples were already guessed, or only mutations remained and were filtered), refilled
            if not guess_pool:
                while len(guess_pool) < 20:
                    p = list(self.digits)
                    random.shuffle(p)
                    t = tuple(p)
                    if t not in guessed_set:
                        guess_pool.append(t)
            
            # Filter out already guessed items (Safety check)
            guessed_set = {tuple(h['guess']) for h in self.history}
            guess_pool = [g for g in guess_pool if g not in guessed_set]

            best_guess = None
            min_expected_entropy = float('inf')
            best_outcomes = []
            
            for guess in guess_pool:
                # Evaluate against the SAMPLE
                exp_ent, outcomes = self.get_distribution_and_expected_entropy(guess, sample_candidates)
                
                # Comparison Logic with Tie-Breaking
                is_better = False
                if exp_ent < min_expected_entropy - 1e-9:
                    is_better = True
                elif abs(exp_ent - min_expected_entropy) < 1e-9:
                    # Tie: Compare Max Feedback
                    max_fb_new = max(o['feedback'] for o in outcomes) if outcomes else -1
                    max_fb_curr = max(o['feedback'] for o in best_outcomes) if best_outcomes else -1
                    
                    if max_fb_new > max_fb_curr:
                         is_better = True
                             
                if is_better:
                    min_expected_entropy = exp_ent
                    best_guess = guess
                    best_outcomes = outcomes
            
            return best_guess, min_expected_entropy, best_outcomes

    def filter_candidates(self, guess, feedback):
        if self.mode == 'memory':
            self.candidates = [
                c for c in self.candidates 
                if self.calculate_feedback(guess, c) == feedback
            ]
        else:
            # Implicit: Just update history
            self.history.append({'guess': guess, 'feedback': feedback})
            # Update Probability Matrix ONLY if the last guess was a random probe
            if self.last_guess_was_random:
                self.update_probability_matrix(guess, feedback)

def format_guess(guess):
    return " ".join(map(str, guess))

def main():
    state_file = 'solver_state.json'
    
    # --- INIT ---
    if len(sys.argv) > 1 and sys.argv[1] == '--init':
        try:
            M = int(sys.argv[2]) if len(sys.argv) > 2 else 5
        except ValueError:
            M = 5
            
        solver = EntropySolver(M)
        
        # Initial State
        state = {
            'M': M,
            'history': []
        }
        if solver.mode == 'implicit':
            state['last_guess_was_random'] = False
        
        if solver.mode == 'memory':
            state['candidates'] = solver.candidates
            count = len(solver.candidates)
        else:
            state['candidates'] = None 
            count = math.factorial(M)
        
        # Save initial sample if any
        if solver.current_sample:
            state['sample'] = [list(c) for c in solver.current_sample]
            
            state['sample'] = [list(c) for c in solver.current_sample]
            
            # Save Probability Matrix
            if hasattr(solver, 'probability_matrix'):
                state['prob_matrix'] = solver.probability_matrix

        with open(state_file, 'w') as f:
            json.dump(state, f)
            
        print(f"Initialized game with M={M} (Mode: {solver.mode})")
        
        # Calculate First Guess
        best_guess, exp_ent, outcomes = solver.find_best_guess()
        
        print("\n--- Round 1 ---")
        if solver.mode == 'memory':
            ent = math.log2(count)
        else:
            ent = math.log2(count) # Approx for M>8
            
        print(f"Current remaining states: {count}")
        print(f"Current Entropy: {ent:.4f} bits")
        print(f"Best Guess: {format_guess(best_guess)}")
        print(f"Expected New Entropy via Sample: {exp_ent:.4f} bits")
        print("\nPredicted Outcomes (Based on Sample/Population):")
        print(f"{'Matches':<10} | {'Prob':<10} | {'New Count':<10} | {'New Entropy'}")
        print("-" * 50)
        for out in outcomes:
            print(f"{out['feedback']:<10} | {out['probability']:.4f}     | {out['new_candidate_count']:<10} | {out['outcome_entropy']:.4f}")

    # --- FEEDBACK ---
    elif len(sys.argv) > 1 and sys.argv[1] == '--feedback':
        if not os.path.exists(state_file):
            print("Error: Game not initialized. Run with --init first.")
            return

        with open(state_file, 'r') as f:
            state = json.load(f)
            
        M = state.get('M', 5)
        solver = EntropySolver(M)
        
        # Restore State
        solver.history = [
            {'guess': tuple(h['guess']), 'feedback': h['feedback']}
            for h in state.get('history', [])
        ]
        
        if solver.mode == 'memory':
            if state.get('candidates'):
                solver.candidates = [tuple(c) for c in state['candidates']]
            else:
                pass
        
        # Restore Sample for Implicit Mode
        if 'sample' in state:
            solver.current_sample = [tuple(c) for c in state['sample']]

        if 'sample' in state:
            solver.current_sample = [tuple(c) for c in state['sample']]
            
        if 'prob_matrix' in state:
            solver.probability_matrix = state['prob_matrix']
            
        solver.last_guess_was_random = state.get('last_guess_was_random', False)


        
        # Parse Input
        try:
            feedback = int(sys.argv[2])
            last_guess_str = sys.argv[3]
            last_guess = tuple(map(int, last_guess_str.split()))
        except (IndexError, ValueError):
            print("Usage: python entropy_solver.py --feedback <matches> <guess_string>")
            return

        print(f"Applying feedback: {feedback} matches for guess {format_guess(last_guess)}")
        solver.filter_candidates(last_guess, feedback)
        
        # Save State
        state['history'] = solver.history
        if solver.mode == 'memory':
            state['candidates'] = solver.candidates
            count = len(solver.candidates)
        else:
            state['candidates'] = None
            # For implicit, we don't know exact count easily
            count = "Unknown (Implicit)"

        with open(state_file, 'w') as f:
            # Serialize tuples as lists for JSON
            # History is already list of dicts with tuples? No, JSON loads lists.
            # We need to make sure we save lists.
            # solver.history uses tuples for guess.
            serializable_history = [
                {'guess': list(h['guess']), 'feedback': h['feedback']}
                for h in solver.history
            ]
            state['history'] = serializable_history
            
            # Save Sample
            if solver.current_sample:
                state['sample'] = [list(c) for c in solver.current_sample]
            
            if solver.current_sample:
                state['sample'] = [list(c) for c in solver.current_sample]
            
            if hasattr(solver, 'probability_matrix'):
                state['prob_matrix'] = solver.probability_matrix
            
            state['last_guess_was_random'] = solver.last_guess_was_random

            json.dump(state, f)

        # Check for Solution (Memory Mode)
        if solver.mode == 'memory':
            if count == 1:
                print(f"\nSolution found! The answer is: {format_guess(solver.candidates[0])}")
                return
            elif count == 0:
                print("\nError: No candidates remaining. Inconsistent feedback.")
                return
        
        # --- NEXT GUESS ---
        print("\nThinking...")
        best_guess, exp_ent, outcomes = solver.find_best_guess()
        
        if best_guess is None:
            if solver.mode == 'implicit':
                print("Could not find consistent candidates in sample. Arguments likely inconsistent or search failed.")
            else:
                print("No best guess found.")
            return

        print(f"\n--- Next Round ---")
        print(f"Current remaining states: {count}")
        if isinstance(count, int) and count > 0:
            print(f"Current Entropy: {math.log2(count):.4f} bits")
            
        print(f"Best Guess: {format_guess(best_guess)}")
        print(f"Expected New Entropy (Sampled): {exp_ent:.4f} bits")
        print("\nPredicted Outcomes (Sampled):")
        print(f"{'Matches':<10} | {'Prob':<10} | {'New Count':<10} | {'New Entropy'}")
        print("-" * 50)
        for out in outcomes:
            print(f"{out['feedback']:<10} | {out['probability']:.4f}     | {out['new_candidate_count']:<10} | {out['outcome_entropy']:.4f}")

    else:
        print("Usage:")
        print("  python entropy_solver.py --init [M]")
        print("  python entropy_solver.py --feedback <matches> \"1 2 3 4 5\"")

if __name__ == "__main__":
    main()
