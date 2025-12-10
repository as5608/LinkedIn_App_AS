import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import joblib


# 1a. Data Load + Prep for EDA

def clean_sm(x):
    return np.where(x == 1,1,0)

def load_and_prep_data():
    s = pd.read_csv("social_media_usage.csv")

    ss = pd.DataFrame({
        "sm_li": clean_sm(s["web1h"]),
        "income": s["income"],
        "education": s["educ2"],
        "parent_raw": s["par"],
        "marital_raw": s["marital"],
        "gender_raw": s["gender"],
        "age": s["age"]
    })

    # establish missing value parameters for each feature
    ss.loc[ss["income"] > 9, "income"] = np.nan
    ss.loc[ss["education"] > 8, "education"] = np.nan
    ss.loc[ss["age"] > 98, "age"] = np.nan

    # clean and create binary variables
    ss["parent"] = ss["parent_raw"].replace({1:1, 2:0})
    ss.loc[ss["parent"] > 1, "parent"] = np.nan

    ss["married"] = ss["marital_raw"].replace({
        1:1,
        2:0,
        3:0,
        4:0,
        5:0,
        6:0
    })
    ss.loc[ss["married"] > 6, "married"] = np.nan

    ss["female"] = ss["gender_raw"].replace({1:0, 2:1})
    ss.loc[ss["female"] > 1, "female"] = np.nan

    # re-define dataframe with cleaned features
    ss = ss[["sm_li", "income", "education", "parent", "married", "female", "age"]]

    # removes missing values
    ss = ss.dropna()

    # convert binary variables back into integers
    int_cols = ["sm_li", "income", "education", "parent", "married", "female"]
    ss[int_cols] = ss[int_cols].astype(int)

    return ss

ss = load_and_prep_data()    

# 1b. Data Prep + Model Training

model_info = joblib.load("linkedin_model.pkl")
log_reg = model_info["model"]
feature_names = model_info["feature_names"]

def make_input(income, education, age, parent, married, female):
    return pd.DataFrame([{
        "income": income,
        "education": education,
        "age": age,
        "parent": parent,
        "married": married,
        "female": female
    }])



# Inserting a break here to help me visualize the split b/w background inputs pulled from Part 1 and actual app page setup below




# 2. Streamlit Page Setup
st.set_page_config(
    page_title = "LinkedIn Usage Predictor",
    page_icon = "📊",
    layout = "wide"
)

st.title("📊 LinkedIn Usage Predictor")
st.subheader("Who is likely to be a LinkedIn User? This app uses a **Logistic Regression** to estimate whether someone is likely to use LinkedIn.")


# 3a. EDA Visual 1: LinkedIn Usage

st.markdown("---")
st.subheader("1. Exploring LinkedIn Usage in the Data")

st.markdown(
    """
    **Understanding how LinkedIn usage varies across different demographic groups can help identify where the platform is most effective for outreach.**

    By exploring usage patterns in the data, we can uncover which audiences are more active on LinkedIn which can inform our marketing strategy.
    """
)

col_eda1, col_eda2 = st.columns([1,1])

with col_eda1:
    st.markdown("**Overall LinkedIn Usage Rate**")
    usage_counts = ss["sm_li"].value_counts().sort_index()
    usage_labels = ["Non-User (0)", "User (1)"]

    fig_usage, ax_usage = plt.subplots(figsize = (4,3))
    ax_usage.bar([0,1], usage_counts.values)
    ax_usage.set_title("Distribution of LinkedIn Usage")
    ax_usage.set_xticks([0,1])
    ax_usage.set_ylabel("Number of Respondents")
    fig_usage.tight_layout()
    st.pyplot(fig_usage, use_container_width = False)

    st.caption(
        "This distribution shows that LinkedIn users make up a smaller portion of the dataset. "
        "Understanding this imbalance helps explain why demographic signals become important in predicting who uses the platform."
)

# 3b. EDA Visual 2: Gender x Age

with col_eda2:
    st.markdown("**LinkedIn Usage by Gender and Age**")

    # create age groups for this visualization
    ss["age_group"] = pd.cut(
        ss["age"],
        bins = [17, 29, 44, 60, 100],
        labels = ["18-29", "30-44", "45-60", "60+"]
    )

    usage_by_gender_age = (
    ss.groupby(["age_group", "female"])["sm_li"]
    .mean()
    .unstack("female")
    )

    fig_ga, ax_ga = plt.subplots(figsize = (4, 3))
    x = np.arange(len(usage_by_gender_age.index))
    width = 0.35

    ax_ga.bar(x - width/2,
              usage_by_gender_age[0].values,
              width,
              color="#4A90E2", #Blue
              label="Male")

    ax_ga.bar(x + width/2,
              usage_by_gender_age[1].values,
              width,
              color="#FF7BAC", #Pink
              label="Female")

    ax_ga.set_title("LinkedIn Usage Rate by Gender and Age Group")
    ax_ga.set_xticks(x)
    ax_ga.set_xticklabels(usage_by_gender_age.index)
    ax_ga.set_ylim(0,1)
    ax_ga.set_xlabel("Age Group")
    ax_ga.set_ylabel("LinkedIn User Rate")
    ax_ga.legend()

    fig_ga.tight_layout()
    st.pyplot(fig_ga, use_container_width = False)

    st.caption(
    "For example, this graph displays how Age and Gender show differences in LinkedIn Usage Rates"
)

# 4. User Inputs
st.markdown("---")
st.header("Set Person Characteristics")


st.markdown(
    """
    **How to use this app:**
    \nAdjust the settings for the demographic characteristics below to see what the model predicts for a person's probability of LinkedIn Usage
    """
)

ui_col = st.container()

with ui_col:

    income_options = {
    1: "Less than $10,000",
    2: "$10,000 to under $20,000",
    3: "$20,000 to under $30,000",
    4: "$30,000 to under $40,000",
    5: "$40,000 to under $50,000",
    6: "$50,000 to under $75,000",
    7: "$75,000 to under $100,000",
    8: "$100,000 to under $150,000",
    9: "$150,000 or more"
    }

    income_label = st.selectbox(
        "Household Income:",
        options = list(income_options.keys()),
        format_func = lambda x: income_options[x]
    )
    income = income_label

    education_options = {
    1: "Less than high school",
    2: "High school incomplete",
    3: "High school graduate",
    4: "Some college, no degree",
    5: "Associate’s degree",
    6: "Bachelor’s degree",
    7: "Some postgraduate/professional schooling",
    8: "Postgraduate or professional degree"
    } 

    education_label = st.selectbox(
        "Highest Education Level:",
        options = list(education_options.keys()),
        format_func = lambda x: education_options[x]
    )
    education = education_label
    

    age = st.slider(
        "Age",
        min_value = 18, max_value = 90, value = 40
    )

    parent_str = st.radio(
        "Parent of a Child Under 18?",
        ["No", "Yes"],
        index = 0
    )
    parent = 1 if parent_str == "Yes" else 0

    married_str = st.radio(
        "Marital Status",
        ["Not Married/Other", "Married"],
        index = 0
    )
    married = 1 if married_str == "Married" else 0

    gender_str = st.radio(
        "Gender",
        ["Male", "Female"],
        index = 0
    )
    female = 1 if gender_str == "Female" else 0


person_input = make_input(
    income = income,
    education = education,
    age = age,
    parent = parent,
    married = married,
    female = female
)
person_input = person_input[feature_names]


# Prediction Section
st.header("Prediction for Selected Profile")

prob_linkedin = log_reg.predict_proba(person_input)[0,1]
pred_class = log_reg.predict(person_input)[0]
pred_label = "LinkedIn User" if pred_class == 1 else "Non-User"

col_pred1, col_pred2 = st.columns(2)

with col_pred1:
    st.metric(label = "Predicted Class", value = pred_label)

with col_pred2:
    st.metric(label = "Probability of LinkedIn Use", value = f"{prob_linkedin:.1%}")

st.caption(
    "Predictions are based on the Logistic Regression model."
)

# 6. Visuals

st.markdown("---")
st.subheader("How does Age, Income and Education impact the predicted probability of a person being a LinkedIn User?")

st.markdown(
    """
    Age, Income, and Education emerged as the strongest demographic predictors of LinkedIn use, making them especially valuable for marketing segmentation.
    These visuals highlight how changes in these characteristics influence the model’s predicted probability. 
    """
)

viz_col1, viz_col2 = st.columns([1,1])

with viz_col1:
    age_range = np.arange(20, 85, 5)
    n = len(age_range)

    age_profile_grid = pd.DataFrame({
        "income": [income] * n,
        "education": [education] * n,
        "age": age_range,
        "parent": [parent] * n,
        "married": [married] * n,
        "female": [female] * n
    })
    profile_grid = age_profile_grid[feature_names]

    prob_curve = log_reg.predict_proba(age_profile_grid)[:, 1]

    fig_age, ax_age = plt.subplots(figsize = (4,3))
    ax_age.plot(age_range, prob_curve, marker = "o")
    ax_age.set_title("Predicted LinkedIn Probability vs Age")
    ax_age.set_xlabel("Age")
    ax_age.set_ylabel("Predicted LinkedIn Probability", fontsize = 9)
    ax_age.set_ylim(0,1)
    fig_age.tight_layout()

    st.pyplot(fig_age, use_container_width = False)

    st.caption(
        "Holding other features constant based on the user's selection,"
        " the graphed line above shows how the predicted probability of "
        "LinkedIn usage changes as Age increases."
    )

with viz_col2:    
    st.markdown("**Income and Education: Probability Heatmap**")

    income_vals = np.arange(1, 10)   # 1–9
    edu_vals = np.arange(1, 9)       # 1–8

    grid = pd.MultiIndex.from_product(
        [income_vals, edu_vals],
        names = ["income", "education"]
    ).to_frame(index = False)

    # Fix other features at the user-selected values
    grid["age"] = age
    grid["parent"] = parent
    grid["married"] = married
    grid["female"] = female

    grid = grid[feature_names]

    grid_probs = log_reg.predict_proba(grid)[:, 1]

    grid["prob"] = grid_probs
    heat = grid.pivot(index = "education", columns = "income", values = "prob")

    fig_heat, ax_heat = plt.subplots(figsize=(4, 3))
    im = ax_heat.imshow(heat.values, origin = "lower", aspect = "auto", vmin = 0, vmax = 1)

    ax_heat.set_title("Predicted LinkedIn Usage Probability")
    ax_heat.set_xticks(np.arange(len(income_vals)))
    ax_heat.set_xticklabels(income_vals)
    ax_heat.set_yticks(np.arange(len(edu_vals)))
    ax_heat.set_yticklabels(edu_vals)
    ax_heat.set_xlabel("Household Income Category (1–9)")
    ax_heat.set_ylabel("Education Level (1–8)")
   

    cbar = fig_heat.colorbar(im, ax = ax_heat)
    cbar.set_label("Probability")

    fig_heat.tight_layout()
    st.pyplot(fig_heat, use_container_width = False)

    st.caption(
        "Each cell shows the model's predicted probability of LinkedIn Use for the selected Age, "
        "Parental Status, Marital Status, and Gender, while varying Income and Education. "
        "Brighter cells indicate combinations where the probability of LinkedIn Use is more likely."
    )

# Appendix

st.sidebar.header("Appendix: Additional Exploratory Data Analysis")

# usage rate by marital status
married_usage = ss.groupby("married")["sm_li"].mean()

fig_m, ax_m = plt.subplots(figsize = (3, 2))
ax_m.bar(
    ["Not Married", "Married"],
    [married_usage.get(0, np.nan), married_usage.get(1, np.nan)],
)
ax_m.set_title("Usage Rate by Marital Status")
ax_m.set_ylim(0,1)
ax_m.set_ylabel("LinkedIn User Rate")
fig_m.tight_layout()

st.sidebar.pyplot(fig_m)

# usage rate by parental status
parent_usage = ss.groupby("parent")["sm_li"].mean()

fig_p, ax_p = plt.subplots(figsize = (3, 2))
ax_p.bar(
    ["Non-Parent", "Parent"],
    [parent_usage.get(0, np.nan), parent_usage.get(1, np.nan)],
)
ax_p.set_title("Usage Rate by Parental Status")
ax_p.set_ylim(0,1)
ax_p.set_ylabel("LinkedIn User Rate")
fig_p.tight_layout()

st.sidebar.pyplot(fig_p)