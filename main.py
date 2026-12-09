import pandas as pd

# 1. Load dataset
df = pd.read_csv("students.csv")

# 2. Inspect dataset
print(df.shape)
print(df.isnull().sum())
print("Duplicates:", df.duplicated().sum())

# 3. Validate and handle missing marks
score_columns = ["Quiz_1", "Quiz_2", "Lab_1", "Lab_2", "Exam"]

raw = df[score_columns]
excused = raw.eq("EX")
scores = raw.apply(pd.to_numeric, errors="coerce")

invalid = raw.notna() & ~excused & (
    scores.isna() | scores.lt(0) | scores.gt(100)
)

if invalid.any().any():
    raise ValueError("Invalid marks found in dataset")

pending = (scores.isna() & ~excused).any(axis=1)

# 4. Calculate averages
df["Quiz_Average"] = scores[["Quiz_1", "Quiz_2"]].mean(axis=1)
df["Lab_Average"] = scores[["Lab_1", "Lab_2"]].mean(axis=1)

# 5. Optional lowest score removal
drop_lowest_quiz = True
drop_lowest_lab = False

if drop_lowest_quiz:
    df["Quiz_Average"] = scores[["Quiz_1", "Quiz_2"]].max(axis=1)

if drop_lowest_lab:
    df["Lab_Average"] = scores[["Lab_1", "Lab_2"]].max(axis=1)

# 6. Weighted scoring
components = pd.DataFrame({
    "Quiz": df["Quiz_Average"],
    "Lab": df["Lab_Average"],
    "Exam": scores["Exam"]
})

weights = pd.Series({
    "Quiz": 0.2,
    "Lab": 0.3,
    "Exam": 0.5
})

weighted_total = components.mul(weights).sum(axis=1)
available_weight = components.notna().mul(weights).sum(axis=1)

df["Final_Score"] = (weighted_total / available_weight).where(
    ~pending & (available_weight > 0)
).round(2)

# 7. Assign grades
def assign_grade(score):
    if pd.isna(score):
        return "Pending"
    elif score >= 90:
        return "A+"
    elif score >= 80:
        return "A"
    elif score >= 70:
        return "B"
    elif score >= 60:
        return "C"
    elif score >= 50:
        return "D"
    else:
        return "F"


df["Grade"] = df["Final_Score"].apply(assign_grade)

# 8. Identify students needing support
def check_performance(score):
    if pd.isna(score):
        return "Incomplete"
    elif score < 50:
        return "Needs Support"
    else:
        return "Satisfactory"


df["Status"] = df["Final_Score"].apply(check_performance)

# 9. Generate student reports
report = df[[
    "Student_ID", "Name", "Subject", "Final_Score",
    "Grade", "Status"
]]

for student_id, student in report.groupby("Student_ID"):
    print("\nStudent:", student["Name"].iloc[0])
    print(student[["Subject", "Final_Score", "Grade", "Status"]]
          .to_string(index=False))

# 10. Export final report
report.to_csv("student_report.csv", index=False)

print("\nStudent report generated successfully!")