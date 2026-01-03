import sys
import math
from entropy_solver import EntropySolver, format_guess

def main():
    try:
        M = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    except ValueError:
        M = 5

    print(f"Starting Interactive Solver for M={M}")
    print("Think of a permutation. I will guess it.")
    print("For each guess, enter the number of matches (0-5).")
    print("Enter 'q' to quit.")
    print("=" * 60)

    solver = EntropySolver(M)
    guesses = 0

    while True:
        guesses += 1
        print(f"\n--- Round {guesses} ---")
        
        # Report state
        if solver.mode == 'memory':
            count = len(solver.candidates)
            entropy = math.log2(count) if count > 0 else 0
            print(f"Candidates: {count} | Entropy: {entropy:.4f} bits")

            if count == 0:
                print("Error: No candidates left! Check your previous feedback.")
                break
            
            if count == 1:
                best_guess = solver.candidates[0]
                print(f"Only one candidate remaining!")
                print(f">>> FINAL GUESS: {format_guess(best_guess)}")
                # Even if it's the final guess, valid input is needed to confirm or exit
                feedback_str = input("Is this correct? (Enter 5 to confirm, or actual matches if wrong): ").strip()
            else:
                # Find best guess
                print("Thinking...")
                best_guess, exp_ent, outcomes = solver.find_best_guess()
                
                print(f">>> MY GUESS: {format_guess(best_guess)}")
                print(f"Expected Info Gain: {entropy - exp_ent:.4f} bits")
                
                # Show predictions for curious users
                print("Predictions (Matches: % / New Count):")
                for out in outcomes:
                    if out['probability'] > 0.01: # Show significant outcomes
                        print(f"  {out['feedback']}: {out['probability']*100:5.1f}%  -> {out['new_candidate_count']:3d} candidates")
                
                feedback_str = input("\nHow many matches? ").strip()
        else:
            # Implicit Mode
            print(f"Candidates: (Implicit) | Entropy: (Unknown)")
            print("Thinking...")
            best_guess, exp_ent, outcomes = solver.find_best_guess()
            
            if best_guess is None:
                print("Error: Could not find valid guess (Implicit sample failed).")
                break
                
            print(f">>> MY GUESS: {format_guess(best_guess)}")
            print(f"Expected Info Gain (Sampled): {exp_ent:.4f} bits")
            
            # Show predictions
            if outcomes:
                print("Predicted Outcomes (Sampled):")
                for out in outcomes:
                    if out['probability'] > 0.01:
                         print(f"  {out['feedback']}: {out['probability']*100:5.1f}%")

            feedback_str = input("\nHow many matches? ").strip()

        if feedback_str.lower() == 'q':
            print("Quitting.")
            break
            
        try:
            feedback = int(feedback_str)
        except ValueError:
            print("Invalid input. Please enter a number between 0 and M.")
            guesses -= 1 # Don't count this invalid turn
            continue
            
        if feedback == M:
            print(f"\nSUCCESS! Solved in {guesses} guesses.")
            break
            
        solver.filter_candidates(best_guess, feedback)

if __name__ == "__main__":
    main()
