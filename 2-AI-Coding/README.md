# AI-Assisted Coding and Debugging

## 1. Introduction

This section demonstrates how I use Generative AI tools to generate Python code, identify programming errors, debug code, and improve program functionality.

## 2. Tools Used

- ChatGPT
- Python
- Streamlit
- Groq API
- VS Code

## 3. AI-Assisted Code Generation

**Task:** Create a Python function to classify bug reports based on their severity.

**Prompt given to AI:**

"Write a Python function that accepts a bug severity and returns whether the bug should receive high priority or normal priority."

**Generated Code:**

```python
def prioritize_bug(severity):
    if severity in ["Critical", "High"]:
        return "High Priority"
    else:
        return "Normal Priority"

print(prioritize_bug("Critical"))
print(prioritize_bug("Low"))
```

**Output:**

```text
High Priority
Normal Priority
```

## 4. AI-Assisted Bug Identification

**Problem:** Consider the following incorrect Python code.

```python
severity = "Low"

if severity == "Critical" or "High":
    print("High Priority")
else:
    print("Normal Priority")
```

**Identified Bug:**

The condition `severity == "Critical" or "High"` is incorrect.

Because the string "High" is always considered truthy, the condition always evaluates to True.

## 5. AI-Assisted Bug Fixing

**Corrected Code:**

```python
severity = "Low"

if severity in ["Critical", "High"]:
    print("High Priority")
else:
    print("Normal Priority")
```

**Correct Output:**

```text
Normal Priority
```

## 6. Testing

| Test Case | Input | Expected Output |
|---|---|---|
| 1 | Critical | High Priority |
| 2 | High | High Priority |
| 3 | Medium | Normal Priority |
| 4 | Low | Normal Priority |

## 7. Learning Outcomes

Through AI-assisted coding, I learned:

- How to generate Python code using AI.
- How to identify logical errors.
- How to correct conditional statements.
- How to test Python programs.
- How to use AI as a programming assistant.

## 8. Conclusion

Generative AI helps developers write code faster, identify errors, understand programming concepts, and improve code quality. This exercise demonstrates the use of AI for Python code generation and debugging.
