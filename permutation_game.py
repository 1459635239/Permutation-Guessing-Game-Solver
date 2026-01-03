import random
import itertools

def generate_permutation(n):
    """Generates a random permutation of numbers 1 to n."""
    numbers = list(range(1, n + 1))
    random.shuffle(numbers)
    return numbers

def get_valid_input(n):
    """Prompts the user for a permutation and validates key constraints."""
    while True:
        try:
            user_input = input(f"请输入一个1到{n}的全排列（数字用空格分隔）: ").strip()
            parts = user_input.split()
            
            if len(parts) != n:
                print(f"输入错误：需要输入{n}个数字，你输入了{len(parts)}个。")
                continue
                
            guess = [int(x) for x in parts]
            
            if sorted(guess) != list(range(1, n + 1)):
                print(f"输入错误：输入的数字必须是1到{n}的全排列，不能有重复或越界。")
                continue
                
            return guess
        except ValueError:
            print("输入错误：请输入有效的整数，用空格分隔。")

def count_correct_positions(target, guess):
    """Counts how many numbers are in the correct position."""
    count = 0
    for t, g in zip(target, guess):
        if t == g:
            count += 1
    return count

def main():
    print("欢迎来到全排列猜数游戏！")
    while True:
        try:
            n_input = input("请输入全排列的大小N (例如 5): ").strip()
            n = int(n_input)
            if n <= 0:
                print("N必须是正整数。")
                continue
            break
        except ValueError:
            print("请输入有效的整数。")

    target_permutation = generate_permutation(n)
    
    # Generate all possible permutations candidates
    candidates = list(itertools.permutations(range(1, n + 1)))
    
    attempts = 0
    print(f"游戏开始！我已经生成了一个1到{n}的全排列。请猜猜看！")

    while True:
        guess = get_valid_input(n)
        attempts += 1
        
        correct_count = count_correct_positions(target_permutation, guess)
        
        # Filter candidates based on the feedback
        new_candidates = []
        for cand in candidates:
            # We treat 'cand' as the potential target.
            # If 'cand' was the target, would it produce the same 'correct_count' for the user's 'guess'?
            if count_correct_positions(cand, guess) == correct_count:
                new_candidates.append(cand)
        candidates = new_candidates
        
        if correct_count == n:
            print(f"恭喜你！完全正确！你一共猜了 {attempts} 次。")
            break
        else:
            print(f"位置对应的正确数字个数: {correct_count}")
            print(f"剩余可能的排列总数: {len(candidates)}")
            if len(candidates) <= 10:
                print("可能的排列如下:")
                for cand in candidates:
                    print(cand)
            else:
                print("可能的排列太多，只显示前10个:")
                for cand in candidates[:10]:
                    print(cand)


if __name__ == "__main__":
    main()
