import random
import math
import sys
from entropy_solver import EntropySolver, format_guess
from prob_solver import ProbSolver

class AutoPlayer:
    def __init__(self, M=5, use_prob_solver=False):
        self.M = M
        self.digits = list(range(1, M + 1))
        self.secret = tuple(random.sample(self.digits, M))
        if use_prob_solver:
            print("[AutoPlayer] Using ProbSolver (Pure Sinkhorn/Matrix).")
            self.solver = ProbSolver(M)
            # ProbSolver simulates 'implicit' mode behavior
            self.solver.mode = 'implicit' 
        else:
            print("[AutoPlayer] Using EntropySolver (HC+Optimization).")
            self.solver = EntropySolver(M)
        self.guesses = 0
        
    def play(self):
        print(f"Game Start! M={self.M}")
        print(f"Secret Permutation (Hidden): {format_guess(self.secret)}")
        print("=" * 60)
        
        while True:
            self.guesses += 1
            print(f"\n--- Round {self.guesses} ---")
            
            # 1. Report current state (before guess)
            if self.solver.mode == 'memory':
                current_candidates_count = len(self.solver.candidates)
                current_entropy = math.log2(current_candidates_count) if current_candidates_count > 0 else 0
                print(f"Current remaining states: {current_candidates_count}")
                print(f"Current Entropy: {current_entropy:.4f} bits")
                
                if current_candidates_count == 1:
                    guess = self.solver.candidates[0]
                    exp_entropy = 0
                    outcomes = []
                    print("Only one candidate remaining. Guessing it directly.")
                    # Skip verify step logic below, assume this is the guess
                else:
                    guess, exp_entropy, outcomes = self.solver.find_best_guess()
            else:
                # Implicit Mode
                print(f"Current remaining states: (Implicit - Approx {math.factorial(self.M)} initial)")
                print(f"Current Entropy: (Unknown)")
                guess, exp_entropy, outcomes = self.solver.find_best_guess()
                
            if guess is None:
                print("Error: Solver could not find a valid guess (Implicit mode failed to sample?).")
                break

            print(f"Best Guess: {format_guess(guess)}")
            if outcomes:
                print(f"Expected New Entropy (Sampled): {exp_entropy:.4f} bits")
                print("\nPredicted Outcomes:")
                print(f"{'Matches':<10} | {'Prob':<10} | {'New Count':<10} | {'New Entropy'}")
                print("-" * 55)
                for out in outcomes:
                    print(f"{out['feedback']:<10} | {out['probability']:.4f}     | {out['new_candidate_count']:<10} | {out['outcome_entropy']:.4f}")
            
            # 3. Calculate actual feedback
            actual_matches = self.solver.calculate_feedback(guess, self.secret)
            print(f"\n>> Actual Feedback: {actual_matches} matches")
            
            # 4. Check potential win
            if guess == self.secret or actual_matches == self.M:
                print("=" * 60)
                print(f"SUCCESS! Found the secret {format_guess(self.secret)} in {self.guesses} guesses.")
                break
            
            # 5. Update solver
            self.solver.filter_candidates(guess, actual_matches)
            
            if self.solver.mode == 'memory' and not self.solver.candidates:
                print("Error: No candidates left! The solver logic or feedback calculation is flawed.")
                break

if __name__ == "__main__":
    M = 5
    use_prob = False
    
    for arg in sys.argv[1:]:
        if arg == '--prob':
            use_prob = True
        else:
            try:
                M = int(arg)
            except ValueError:
                pass
    
    player = AutoPlayer(M, use_prob_solver=use_prob)
    player.play()
