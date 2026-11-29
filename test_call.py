from graph import app

# Simulate 3 calls
tests = [
    "Mujhe GST notice aaya hai, mismatch bol rahe hain",
    "Mera ITR defective ho gaya hai",
    "Meri filing hui kya?",
    "CA se baat karni hai"
]

for msg in tests:
    print(f"\nUSER: {msg}")
    result = app.invoke({"phone": "9876543210", "user_message": msg})
    print(f"AGENT: {result['response']}")