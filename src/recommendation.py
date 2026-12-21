"""Supportive, practical, non-judgmental academic recommendation engine."""

from __future__ import annotations

from typing import Dict, List


def generate_recommendations(
    student_input: Dict,
    predicted_score: float,
    predicted_level: str,
    predicted_result: str,
) -> List[Dict[str, str]]:
    """Return personalized, supportive learning recommendations based on inputs and predictions.

    Each item is a dict with keys: ``category``, ``priority`` ('high', 'medium', 'positive'),
    ``title``, and ``advice``.
    """
    recommendations: List[Dict[str, str]] = []

    attendance = float(student_input.get("attendance_percentage", 0))
    study_hours = float(student_input.get("study_hours_per_day", 0))
    prev_score = float(student_input.get("previous_exam_score", 0))
    assignments = float(student_input.get("assignment_completion_percentage", 0))
    participation = float(student_input.get("class_participation_score_1_to_10", 0))
    revision_days = float(student_input.get("revision_days_per_week", 0))
    sleep_hours = float(student_input.get("sleep_hours_per_day", 0))
    extra_hours = float(student_input.get("extracurricular_hours_per_week", 0))
    internet = str(student_input.get("internet_access", "Yes"))
    tuition = str(student_input.get("extra_tuition", "No"))

    # Attendance
    if attendance < 70:
        recommendations.append(
            {
                "category": "Attendance",
                "priority": "high",
                "title": "Check in on attendance barriers",
                "advice": (
                    f"Attendance is currently {attendance:.1f}%. Consider having a supportive "
                    "conversation with teachers or mentors to identify any schedule, health, "
                    "or transport barriers, and plan ways to catch up on missed class notes."
                ),
            }
        )
    elif attendance < 82:
        recommendations.append(
            {
                "category": "Attendance",
                "priority": "medium",
                "title": "Build steady classroom attendance",
                "advice": (
                    f"Attendance is {attendance:.1f}%. Aiming gradually toward 85%+ can help "
                    "maintain continuity with classroom explanations and make exam revision smoother."
                ),
            }
        )

    # Assignment completion
    if assignments < 60:
        recommendations.append(
            {
                "category": "Assignments",
                "priority": "high",
                "title": "Create a manageable assignment schedule",
                "advice": (
                    f"Assignment completion is {assignments:.0f}%. Breaking upcoming tasks into "
                    "small daily checklists with short deadlines can reduce overwhelm and build "
                    "steady momentum."
                ),
            }
        )
    elif assignments < 78:
        recommendations.append(
            {
                "category": "Assignments",
                "priority": "medium",
                "title": "Keep assignment progress consistent",
                "advice": (
                    f"With {assignments:.0f}% completion, setting a fixed weekly review slot "
                    "for pending tasks can strengthen understanding of core topics before tests."
                ),
            }
        )

    # Study hours
    if study_hours < 2.0:
        recommendations.append(
            {
                "category": "Study Routine",
                "priority": "high",
                "title": "Start a realistic, consistent study timetable",
                "advice": (
                    f"Daily study time is {study_hours:.1f} hours. Adding even two focused "
                    "30–40 minute sessions with short breaks (for example, the Pomodoro technique) "
                    "can create a sustainable routine without burnout."
                ),
            }
        )
    elif study_hours < 3.0:
        recommendations.append(
            {
                "category": "Study Routine",
                "priority": "medium",
                "title": "Sharpen focus during study blocks",
                "advice": (
                    f"At {study_hours:.1f} hours/day, pairing current study time with active "
                    "recall (self-quizzing and summarizing concepts in your own words) can boost retention."
                ),
            }
        )
    elif study_hours > 6.5:
        recommendations.append(
            {
                "category": "Well-being",
                "priority": "medium",
                "title": "Protect rest and recovery time",
                "advice": (
                    f"Studying {study_hours:.1f} hours/day shows strong commitment. Ensure "
                    "regular breaks and downtime so learning stays sustainable and stress remains low."
                ),
            }
        )

    # Previous exam score
    if prev_score < 50:
        recommendations.append(
            {
                "category": "Exam Preparation",
                "priority": "high",
                "title": "Plan supportive topic-wise revision",
                "advice": (
                    f"The previous exam score is {prev_score:.1f}%. Grouping subjects into "
                    "'comfortable', 'needs review', and 'challenging' topics helps focus practice "
                    "on high-value foundational concepts first."
                ),
            }
        )
    elif prev_score < 68:
        recommendations.append(
            {
                "category": "Exam Preparation",
                "priority": "medium",
                "title": "Practice with past papers and feedback",
                "advice": (
                    f"With a previous score of {prev_score:.1f}%, reviewing missed questions "
                    "from past quizzes and practicing timed sets can turn near-misses into confident points."
                ),
            }
        )

    # Class participation
    if participation <= 4:
        recommendations.append(
            {
                "category": "Participation",
                "priority": "medium",
                "title": "Try low-pressure classroom engagement",
                "advice": (
                    f"Participation is rated {participation:.0f}/10. Starting small—such as "
                    "preparing one question before class, joining a pair discussion, or asking "
                    "doubts after class—can gradually build confidence."
                ),
            }
        )

    # Revision consistency
    if revision_days < 3:
        recommendations.append(
            {
                "category": "Revision",
                "priority": "medium",
                "title": "Spread revision across the week",
                "advice": (
                    f"Revision currently happens {revision_days:.0f} day(s)/week. Using spaced "
                    "revision—even 20 minutes on 4 to 5 days—supports stronger long-term memory "
                    "than last-minute cramming."
                ),
            }
        )

    # Sleep balance
    if sleep_hours < 6.5:
        recommendations.append(
            {
                "category": "Well-being",
                "priority": "high",
                "title": "Prioritize restorative sleep",
                "advice": (
                    f"Sleep averages {sleep_hours:.1f} hours/day. Aiming for 7–9 hours supports "
                    "concentration, memory consolidation, and overall energy during classes."
                ),
            }
        )
    elif sleep_hours > 9.5:
        recommendations.append(
            {
                "category": "Well-being",
                "priority": "medium",
                "title": "Check daily energy and routine balance",
                "advice": (
                    f"Sleep averages {sleep_hours:.1f} hours/day. Keeping consistent sleep and "
                    "wake times can make daytime study hours feel more energizing and predictable."
                ),
            }
        )

    # Extracurricular balance
    if extra_hours > 8.5:
        recommendations.append(
            {
                "category": "Time Balance",
                "priority": "medium",
                "title": "Balance activities with exam prep",
                "advice": (
                    f"Extracurriculars take {extra_hours:.1f} hours/week, which is great for "
                    "holistic growth. A simple weekly planner can help protect dedicated study "
                    "blocks during busy assessment weeks."
                ),
            }
        )

    # Resources / support
    if internet == "No":
        recommendations.append(
            {
                "category": "Learning Resources",
                "priority": "medium",
                "title": "Explore offline and school-based study resources",
                "advice": (
                    "Since home internet access is listed as No, school libraries, printed "
                    "workbooks, offline videos, and peer study groups can provide reliable extra practice."
                ),
            }
        )

    if (predicted_score < 55 or predicted_result == "Fail" or predicted_level in ("At Risk", "Needs Improvement")) and tuition == "No":
        recommendations.append(
            {
                "category": "Academic Support",
                "priority": "high",
                "title": "Consider guided mentoring or peer support",
                "advice": (
                    "The model estimates room to grow on the upcoming exam. Structured support—"
                    "such as teacher office hours, peer tutoring, or targeted extra coaching—can "
                    "help clarify tricky concepts early."
                ),
            }
        )

    # Positive reinforcement
    if predicted_score >= 70 or predicted_level in ("Good", "Excellent"):
        recommendations.append(
            {
                "category": "Keep Going",
                "priority": "positive",
                "title": "Maintain effective learning habits",
                "advice": (
                    f"The predicted score ({predicted_score:.1f}) reflects strong academic momentum. "
                    "Continue balancing consistent revision, rest, and challenging practice problems, "
                    "and consider helping peers in study groups to deepen mastery."
                ),
            }
        )

    if not recommendations:
        recommendations.append(
            {
                "category": "Steady Progress",
                "priority": "positive",
                "title": "Build on your balanced routine",
                "advice": (
                    "Your current habits look well-balanced. Keep tracking weekly goals, "
                    "practicing active recall before quizzes, and checking in with teachers "
                    "whenever new topics feel unfamiliar."
                ),
            }
        )

    priority_order = {"high": 0, "medium": 1, "positive": 2}
    recommendations.sort(key=lambda r: priority_order.get(r["priority"], 3))
    return recommendations
