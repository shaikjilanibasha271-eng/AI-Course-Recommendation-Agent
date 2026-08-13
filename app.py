import streamlit as st
import pandas as pd
import os
from recommender_agent import (
    CourseRecommender,
    create_and_save_faiss_index,
)

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI Course Recommendation Agent",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>

.main-header{
    font-size:42px;
    font-weight:bold;
    color:#1f77b4;
    text-align:center;
}

.sub-header{
    font-size:18px;
    color:gray;
    text-align:center;
}

.course-card{
    background:#f8f9fa;
    padding:20px;
    border-radius:10px;
    border-left:6px solid #1f77b4;
    margin-bottom:15px;
}

.reason-box{
    background:#eef7ff;
    padding:12px;
    border-radius:8px;
    margin-top:10px;
}

.skill-box{
    background:#fff3cd;
    padding:15px;
    border-radius:10px;
}

.learning-box{
    background:#e8f5e9;
    padding:15px;
    border-radius:10px;
}

.price-tag{
    background:#e8f5e9;
    padding:4px 10px;
    border-radius:20px;
    font-weight:bold;
}

.score-tag{
    background:#e3f2fd;
    padding:4px 10px;
    border-radius:20px;
    font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Initialize System
# -----------------------------
def initialize_system():

    csv_path = "FutureSkills Prime_data.csv"

    if (
        not os.path.exists("course_index.faiss")
        or not os.path.exists("processed_courses.csv")
    ):

        if os.path.exists(csv_path):

            with st.spinner("Preparing AI Recommendation Engine..."):

                create_and_save_faiss_index(csv_path)

            st.success("Recommendation Engine Ready.")

        else:

            st.error(f"{csv_path} not found.")

            return None

    try:

        recommender = CourseRecommender()

        if recommender.is_ready():

            return recommender

        return None

    except Exception as e:

        st.error(e)

        return None


# -----------------------------
# Display Course Card
# -----------------------------
def display_course_card(course, score, rank):

    st.markdown(
        f"""
<div class="course-card">

<h3>{rank}. {course['Title']}</h3>

<b>Provider:</b> {course['Offered_by']}<br>

<b>Domain:</b> {course['Domain']}<br>

<b>Duration:</b> {course['Duration']}<br><br>

<span class="price-tag">
₹{course['Price']}
</span>

&nbsp;&nbsp;

<span class="score-tag">
Similarity : {score:.3f}
</span>

</div>
""",
        unsafe_allow_html=True,
    )
def main():

    # =============================
    # HEADER
    # =============================

    st.markdown(
        '<h1 class="main-header">🎓 AI Course Recommendation Agent</h1>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="sub-header">Personalized Learning Path using AI + FAISS + Semantic Search</p>',
        unsafe_allow_html=True
    )

    recommender = initialize_system()

    if recommender is None:
        st.stop()

    # =============================
    # SIDEBAR
    # =============================

    with st.sidebar:

        st.header("📌 About")

        st.info(
            """
This AI Agent helps students choose the best learning path.

Features:

✅ Student Profile Analysis

✅ AI Course Recommendations

✅ Skill Gap Analysis

✅ Learning Path

✅ Semantic Search using FAISS
"""
        )

        st.header("📖 Sample Goals")

        st.write("• Java Full Stack Developer")

        st.write("• Data Scientist")

        st.write("• AI Engineer")

        st.write("• Cloud Engineer")

        st.write("• Business Analyst")

        st.write("• Cyber Security")

    # =============================
    # STUDENT PROFILE
    # =============================

    st.markdown("---")

    st.subheader("👨‍🎓 Student Profile")

    left, right = st.columns(2)

    with left:

        student_name = st.text_input(
            "Student Name"
        )

        background = st.selectbox(
            "Education Background",
            [
                "B.E. CSE",
                "B.E. ECE",
                "B.E. Mechanical",
                "B.Sc",
                "B.Com",
                "MBA",
                "Other"
            ]
        )

        experience = st.selectbox(
            "Experience Level",
            [
                "Beginner",
                "Intermediate",
                "Advanced"
            ]
        )

    with right:

        goal = st.text_input(
            "Career Goal",
            placeholder="Example : Java Full Stack Developer"
        )

        skills = st.text_area(
            "Current Skills",
            placeholder="Example : Java, SQL, HTML, CSS"
        )

    num_recommendations = st.slider(
        "Number of Recommendations",
        1,
        10,
        5
    )

    generate = st.button(
        "🚀 Generate Learning Path",
        use_container_width=True,
        type="primary"
    )
        # =============================
    # GENERATE RECOMMENDATIONS
    # =============================

    if generate:

        if goal.strip() == "":

            st.warning("Please enter your career goal.")

            st.stop()

        profile_query = f"""
        Background: {background}
        Skills: {skills}
        Goal: {goal}
        Experience: {experience}
        """

        with st.spinner("🤖 AI Agent is analysing your profile..."):

            try:

                recommendations = recommender.get_recommendations(
                    profile_query,
                    top_k=num_recommendations
                )

            except Exception as e:

                st.error(e)

                st.stop()

        if len(recommendations) == 0:

            st.warning("No suitable courses found.")

            st.stop()

        st.success(
            f"Generated {len(recommendations)} personalized recommendations."
        )

        st.markdown("---")

        st.subheader("👤 Student Summary")

        c1, c2 = st.columns(2)

        with c1:

            st.write(f"**Student:** {student_name}")

            st.write(f"**Education:** {background}")

            st.write(f"**Experience:** {experience}")

        with c2:

            st.write(f"**Goal:** {goal}")

            st.write(f"**Skills:** {skills}")

        st.markdown("---")

        st.subheader("🛣 Personalized Learning Path")

        for rank, (course, score) in enumerate(recommendations, start=1):

            display_course_card(course, score, rank)
                        # -----------------------------
            # AI Reason
            # -----------------------------

            st.markdown(
                f"""
<div class="reason-box">

<b>🤖 Why this course?</b>

This course is recommended because your goal is
<b>{goal}</b> and you already possess
<b>{skills}</b>.

The semantic similarity score indicates that this course closely
matches your career objective and will strengthen your knowledge
in the <b>{course['Domain']}</b> domain.

</div>
""",
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # ===========================
        # SKILL GAP ANALYSIS
        # ===========================

        st.subheader("📈 Skill Gap Analysis")

        required_skills = {
            "Java Full Stack Developer": [
                "Java",
                "SQL",
                "JDBC",
                "Spring Boot",
                "REST API",
                "React",
                "Git",
            ],

            "Data Scientist": [
                "Python",
                "Pandas",
                "NumPy",
                "Machine Learning",
                "Statistics",
                "SQL",
            ],

            "AI Engineer": [
                "Python",
                "Machine Learning",
                "Deep Learning",
                "TensorFlow",
                "PyTorch",
                "LLMs",
            ],

            "Cloud Engineer": [
                "AWS",
                "Docker",
                "Kubernetes",
                "Linux",
                "Networking",
            ],
        }

        required = required_skills.get(
            goal,
            []
        )

        student_skill_list = [
            x.strip().lower()
            for x in skills.split(",")
            if x.strip()
        ]

        missing = []

        for skill in required:

            if skill.lower() not in student_skill_list:

                missing.append(skill)

        if missing:

            st.warning("The following skills are recommended for your goal:")

            for skill in missing:

                st.write("❌", skill)

        else:
            st.success("Excellent! You already possess the required skills.")
            st.markdown("---")

        # ==================================
        # LEARNING ROADMAP
        # ==================================

        st.subheader("🛣 Recommended Learning Timeline")

        timeline = []

        for i, (course, score) in enumerate(recommendations, start=1):

            timeline.append({
                "Step": i,
                "Course": course["Title"],
                "Estimated Duration": "2-3 Weeks"
            })

        timeline_df = pd.DataFrame(timeline)

        st.dataframe(
            timeline_df,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("---")

        # ==================================
        # ESTIMATED COMPLETION TIME
        # ==================================

        total_weeks = len(recommendations) * 3

        months = round(total_weeks / 4)

        st.info(
            f"📅 Estimated time to complete this learning path: **{months} Months**"
        )

        # ==================================
        # CAREER OUTCOME
        # ==================================

        st.success(
            f"""
🎯 Career Outcome

After completing this roadmap you will be well prepared for roles such as:

• {goal}

• Entry-Level Software Engineer

• Internship Opportunities

• Technical Interviews
"""
        )

        # ==================================
        # AI CONFIDENCE SCORE
        # ==================================

        confidence = (
            sum(score for _, score in recommendations)
            / len(recommendations)
        ) * 100

        confidence = min(confidence, 100)

        st.metric(
            "🤖 AI Confidence Score",
            f"{confidence:.1f}%"
        )

        st.progress(confidence / 100)

        st.markdown("---")

        # ==================================
        # LEARNING TIPS
        # ==================================

        st.subheader("💡 AI Learning Tips")

        st.markdown("""
- Complete one course at a time.
- Build a project after every 2 courses.
- Practice coding every day.
- Upload projects to GitHub.
- Update your LinkedIn profile.
- Prepare for interviews after completing the roadmap.
""")


        st.markdown("---")

        # ==================================
        # RECOMMENDATION STATISTICS
        # ==================================

        st.subheader("📊 Recommendation Statistics")

        avg_price = sum(course["Price"] for course, _ in recommendations) / len(recommendations)

        highest_similarity = max(score for _, score in recommendations)

        lowest_similarity = min(score for _, score in recommendations)

        stat1, stat2, stat3 = st.columns(3)

        with stat1:
            st.metric(
                "📚 Courses Recommended",
                len(recommendations)
            )

        with stat2:
            st.metric(
                "💰 Average Course Price",
                f"₹{avg_price:,.0f}"
            )

        with stat3:
            st.metric(
                "🎯 Best Match",
                f"{highest_similarity:.3f}"
            )

        st.markdown("---")

        # ==================================
        # STUDENT PROFILE SUMMARY
        # ==================================

        st.subheader("📝 Student Profile Summary")

        summary = {
            "Student Name": student_name,
            "Education": background,
            "Experience": experience,
            "Career Goal": goal,
            "Current Skills": skills,
            "Missing Skills": ", ".join(missing) if missing else "None"
        }

        st.json(summary)

        st.markdown("---")

        # ==================================
        # DOWNLOAD ROADMAP
        # ==================================

        st.subheader("📥 Download Learning Roadmap")

        roadmap_df = pd.DataFrame([
            {
                "Step": i,
                "Course": course["Title"],
                "Provider": course["Offered_by"],
                "Domain": course["Domain"],
                "Duration": course["Duration"],
                "Price": course["Price"],
                "Similarity Score": round(score, 3)
            }
            for i, (course, score) in enumerate(recommendations, start=1)
        ])

        csv = roadmap_df.to_csv(index=False)

        st.download_button(
            label="📄 Download Learning Path (CSV)",
            data=csv,
            file_name="learning_path.csv",
            mime="text/csv"
        )

        st.markdown("---")

        # ==================================
        # FINAL AI MESSAGE
        # ==================================

        st.success(
            f"""
🎉 Congratulations {student_name if student_name else 'Student'}!

Your personalized AI learning roadmap has been successfully generated.

Follow this roadmap in order for the best results.

Good luck on your journey to becoming a **{goal}** 🚀
"""
        )
                # ==================================
        # PROJECT HIGHLIGHTS
        # ==================================

        st.markdown("---")

        st.subheader("🚀 Why These Recommendations?")

        st.info("""
This AI Agent follows these steps:

1️⃣ Understands your education background

2️⃣ Analyzes your current skills

3️⃣ Identifies your career goal

4️⃣ Searches similar courses using FAISS Semantic Search

5️⃣ Generates a personalized learning roadmap

6️⃣ Identifies missing skills

7️⃣ Suggests the best order to learn
""")

        st.markdown("---")

        st.subheader("🛠 Technologies Used")

        tech1, tech2, tech3 = st.columns(3)

        with tech1:
            st.success("""
Python

Streamlit

Pandas
""")

        with tech2:
            st.success("""
FAISS

Sentence Transformers

Semantic Search
""")

        with tech3:
            st.success("""
Artificial Intelligence

Machine Learning

Recommendation System
""")

        st.markdown("---")

        st.subheader("⭐ AI Recommendation Summary")

        st.write(f"👤 Student : **{student_name if student_name else 'N/A'}**")
        st.write(f"🎓 Background : **{background}**")
        st.write(f"🎯 Goal : **{goal}**")
        st.write(f"📚 Courses Recommended : **{len(recommendations)}**")

        if missing:
            st.write("📈 Skill Gap:")
            for skill in missing:
                st.write(f"- {skill}")

        st.markdown("---")

    # ==================================
    # FOOTER
    # ==================================

    st.markdown(
        """
---
<div style='text-align:center;padding:20px;'>

<h3>🎓 AI Course Recommendation Agent</h3>

Built using

Python • Streamlit • FAISS • Sentence Transformers

Rooman AI Challenge Project

</div>
""",
        unsafe_allow_html=True
    )
    # ==================================
# RUN APPLICATION
# ==================================

if __name__ == "__main__":
    main()