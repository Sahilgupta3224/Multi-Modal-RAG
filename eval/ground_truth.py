# Evaluation Ground Truth Dataset
# Each entry: question, ground_truth_answer
# These are the reference answers used to compute Context Recall.
# Adjust these to match facts in YOUR PDF files.

GROUND_TRUTH = [
    {
        "question": "Compare the computational complexity of self-attention vs recurrent layers.",
        "ground_truth": (
            "Self-attention has a complexity of O(n^2 * d) per layer where n is the sequence length "
            "and d is the representation dimension, while recurrent layers have O(n * d^2). "
            "Self-attention connects all positions with a constant number of operations whereas "
            "recurrent models require O(n) sequential operations."
        ),
    },
    {
        "question": "Do you accept debit cards?",
        "ground_truth": (
            "Yes, the restaurant accepts debit cards as a payment method."
        ),
    },
    {
        "question": "What were the expenses of supplies in 2001?",
        "ground_truth": (
            "The supplies expenses in 2001 are listed in the financial table of the restaurant document."
        ),
    },
]
