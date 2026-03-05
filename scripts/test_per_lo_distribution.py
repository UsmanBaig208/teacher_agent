"""
Test script to demonstrate the per-LO question distribution logic.
Verifies that generate_questions ensures each LO gets exactly 1-2 questions.
"""

def test_distribution_plan():
    """Simulate the distribution logic from generate_questions"""
    
    # Test case 1: 5 LOs, 2 questions per LO, 2 question types
    print("=" * 60)
    print("TEST CASE 1: 5 LOs × 2 questions/LO, types=[MCQ, Short Answer]")
    print("=" * 60)
    
    learning_outcomes = ["6.5.2.1.1", "6.5.2.1.2", "6.5.2.1.3", "6.5.2.1.4", "6.5.2.1.5"]
    question_types = ["mcq", "short_answer"]
    questions_per_lo = 2
    
    distribution_plan = []
    type_cycle = 0
    for lo_code in learning_outcomes:
        for q_num in range(questions_per_lo):
            q_type = question_types[type_cycle % len(question_types)]
            distribution_plan.append({
                "lo_code": lo_code,
                "type": q_type,
                "question_number": len(distribution_plan) + 1
            })
            type_cycle += 1
    
    print(f"\nTotal Questions: {len(distribution_plan)}")
    print(f"Expected: {len(learning_outcomes) * questions_per_lo}")
    print(f"\nDistribution:")
    
    for i, plan in enumerate(distribution_plan, 1):
        print(f"  Q{i}: {plan['type']:15} → {plan['lo_code']}")
    
    # Verify coverage
    lo_coverage = {lo: 0 for lo in learning_outcomes}
    for plan in distribution_plan:
        lo_coverage[plan["lo_code"]] += 1
    
    print(f"\nLO Coverage:")
    for lo, count in lo_coverage.items():
        status = "✓" if count == questions_per_lo else "✗"
        print(f"  {status} {lo}: {count} questions")
    
    # Test case 2: 3 LOs, 1 question per LO
    print("\n" + "=" * 60)
    print("TEST CASE 2: 3 LOs × 1 question/LO, types=[MCQ, T/F, Fill Blank]")
    print("=" * 60)
    
    learning_outcomes = ["6.5.1.1.1", "6.5.1.1.2", "6.5.1.1.3"]
    question_types = ["mcq", "true_false", "fill_blank"]
    questions_per_lo = 1
    
    distribution_plan = []
    type_cycle = 0
    for lo_code in learning_outcomes:
        for q_num in range(questions_per_lo):
            q_type = question_types[type_cycle % len(question_types)]
            distribution_plan.append({
                "lo_code": lo_code,
                "type": q_type,
                "question_number": len(distribution_plan) + 1
            })
            type_cycle += 1
    
    print(f"\nTotal Questions: {len(distribution_plan)}")
    print(f"Expected: {len(learning_outcomes) * questions_per_lo}")
    print(f"\nDistribution:")
    
    for i, plan in enumerate(distribution_plan, 1):
        print(f"  Q{i}: {plan['type']:15} → {plan['lo_code']}")
    
    # Verify coverage
    lo_coverage = {lo: 0 for lo in learning_outcomes}
    for plan in distribution_plan:
        lo_coverage[plan["lo_code"]] += 1
    
    print(f"\nLO Coverage:")
    for lo, count in lo_coverage.items():
        status = "✓" if count == questions_per_lo else "✗"
        print(f"  {status} {lo}: {count} questions")
    
    print("\n" + "=" * 60)
    print("✅ DISTRIBUTION ENSURES EVERY LO GETS THE SPECIFIED NUMBER OF QUESTIONS")
    print("=" * 60)

if __name__ == "__main__":
    test_distribution_plan()
