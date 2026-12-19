def prioritize_bug(severity):
    if severity in ["Critical", "High"]:
        return "High Priority"
    else:
        return "Normal Priority"


# Test cases
test_cases = ["Critical", "High", "Medium", "Low"]

for severity in test_cases:
    result = prioritize_bug(severity)
    print(severity, ":", result)
