import math
import random
from collections import defaultdict

# Configuration 
N = 3  # n-gram order
VARIANTS = ["AU", "GB", "US"]
BASE_DIR = r"C:/Add/Your/Base/Directory/Here/For/TrainFiles"

TRAIN_FILES = {
    "AU": rf"{BASE_DIR}\training_data_AU.txt",
    "GB": rf"{BASE_DIR}\training_data_GB.txt",
    "US": rf"{BASE_DIR}\training_data_US.txt",
}
TEST_FILE = rf"{BASE_DIR}\test_data.txt"
GENERATED_LEN = 200   # characters to generate per sample
NUM_GENERATED = 5    # samples per model

# STEP 1: Build character n-gram LMs 

def preprocess(text: str) -> str:
    """Lowercase and collapse whitespace; keep all letters/punctuation."""
    return " ".join(text.lower().split())


def build_ngram_model(filepath: str, n: int) -> dict:
    
    # Build a character-level n-gram model with add-1 (Laplace) smoothing.
    
    counts = defaultdict(lambda: defaultdict(int))
    vocab = set()

    with open(filepath, encoding="utf-8") as fh:
        for line in fh:
            text = preprocess(line.strip())
            if not text:
                continue
            # Pad with (n-1) start tokens so every character has a full context
            padded = " " * (n - 1) + text + " "
            for i in range(n - 1, len(padded)):
                context = padded[i - (n - 1): i]
                char = padded[i]
                counts[context][char] += 1
                vocab.add(char)

    return {"counts": dict(counts), "vocab": vocab, "n": n}


def log_prob(model: dict, context: str, char: str) -> float:
    
    # Log-probability of `char` given `context` using add-1 smoothing.
    
    V = len(model["vocab"])
    ctx_dict = model["counts"].get(context, {})
    total = sum(ctx_dict.values())
    count = ctx_dict.get(char, 0)
    # Add-1 smoothing: (count + 1) / (total + V)
    return math.log((count + 1) / (total + V))


# STEP 2: Shannon string generation 

def generate_string(model: dict, length: int = 200, seed_context: str = None) -> str:
    
    n = model["n"]
    ctx = seed_context if seed_context else " " * (n - 1)
    out = []
    vocab = sorted(model["vocab"])
    V = len(vocab)

    for _ in range(length):
        ctx_dict = model["counts"].get(ctx, {})
        total = sum(ctx_dict.values())
        # Build probability distribution (add-1 smoothed)
        probs = [(ctx_dict.get(c, 0) + 1) / (total + V) for c in vocab]
        # Sample
        r = random.random()
        acc = 0.0
        chosen = vocab[-1]
        for c, p in zip(vocab, probs):
            acc += p
            if r <= acc:
                chosen = c
                break
        out.append(chosen)
        # Slide context window
        ctx = (ctx + chosen)[-(n - 1):]

    return "".join(out)


# STEP 3: Perplexity computation 

def perplexity(model: dict, text: str) -> float:
    
    # Compute the perplexity of `text` under `model`.
    # PP = exp( -1/M * sum_i log P(c_i | context_i) )
    
    n = model["n"]
    padded = " " * (n - 1) + preprocess(text) + " "
    M = len(padded) - (n - 1)
    if M <= 0:
        return float("inf")

    log_sum = 0.0
    for i in range(n - 1, len(padded)):
        context = padded[i - (n - 1): i]
        char = padded[i]
        log_sum += log_prob(model, context, char)

    return math.exp(-log_sum / M)


# STEP 4: Classification and accuracy 

def classify(models: dict, text: str) -> str:
    """Return the variant whose LM gives the lowest perplexity for `text`."""
    pp = {variant: perplexity(m, text) for variant, m in models.items()}
    return min(pp, key=pp.get), pp


def main():
    random.seed(42)

    # --------------------------------------------------------------------------
    print("=" * 70)
    print("STEP 1 — Training 3-gram character language models")
    print("=" * 70)

    models = {}
    for variant in VARIANTS:
        models[variant] = build_ngram_model(TRAIN_FILES[variant], N)
        vocab_size = len(models[variant]["vocab"])
        ctx_count = len(models[variant]["counts"])
        print(f"  [{variant}]  vocab size: {vocab_size:4d} | unique contexts: {ctx_count:7,d}")

    # --------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 2 — Generating 5 random strings per model (Shannon method)")
    print("=" * 70)

    for variant in VARIANTS:
        print(f"\n  ── {variant} ──")
        for i in range(NUM_GENERATED):
            s = generate_string(models[variant], length=GENERATED_LEN)
            print(f"  [{i+1}] {s[:120]}{'...' if len(s) > 120 else ''}")

    # --------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 3 — Perplexity of test sentences under each LM")
    print("=" * 70)

    test_sentences = []
    with open(TEST_FILE, encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split("\t", 1)
            if len(parts) == 2:
                test_sentences.append((parts[0], parts[1]))

    header = f"  {'True':4s}  {'Sentence (first 50 chars)':52s}  {'PP_AU':>8}  {'PP_GB':>8}  {'PP_US':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for true_label, sentence in test_sentences:
        pp_au = perplexity(models["AU"], sentence)
        pp_gb = perplexity(models["GB"], sentence)
        pp_us = perplexity(models["US"], sentence)
        preview = sentence[:50].ljust(50)
        print(f"  {true_label:4s}  {preview}  {pp_au:8.2f}  {pp_gb:8.2f}  {pp_us:8.2f}")

    # --------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 4 — Classification accuracy on test data")
    print("=" * 70)

    correct = 0
    total = len(test_sentences)
    per_class = {v: {"correct": 0, "total": 0} for v in VARIANTS}

    print(f"\n  {'True':4s}  {'Predicted':9s}  {'Match':5s}  Sentence (first 60 chars)")
    print("  " + "-" * 85)

    for true_label, sentence in test_sentences:
        predicted, pp = classify(models, sentence)
        match = "✓" if predicted == true_label else "✗"
        if predicted == true_label:
            correct += 1
        per_class[true_label]["total"] += 1
        per_class[true_label]["correct"] += int(predicted == true_label)
        preview = sentence[:60]
        print(f"  {true_label:4s}  {predicted:9s}  {match:5s}  {preview}")

    overall_acc = correct / total * 100
    print(f"\n  Overall accuracy: {correct}/{total} = {overall_acc:.1f}%")
    print()
    for v in VARIANTS:
        c = per_class[v]["correct"]
        t = per_class[v]["total"]
        acc = c / t * 100 if t > 0 else 0
        print(f"  [{v}] {c}/{t} correct = {acc:.1f}%")


if __name__ == "__main__":
    main()
