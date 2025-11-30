import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import joblib

#Main content

df = pd.read_csv('insurance.csv')

st.title('🏥 Personal Medical Cost EDA + ML Prediction Using Regression')
st.write('This is my first ever EDA + ML project where I explore a dataset dedicated to the cost of treatment of different patients.')

st.header('Dataset preview')
st.write(f'The dataset is taken from Kaggle which contains {df.shape[0]} rows and {df.shape[1]} columns')

st.subheader('Content of columns')
st.write('''
    • **age**: Age of primary beneficiary \n
    • **sex**: Insurance contractor gender, female, male \n
    • **bmi**: Body mass index, providing an understanding of body, weights that are relatively high or low relative to height, objective index of body weight (kg / m ^ 2) using the ratio of height to weight, ideally 18.5 to 24.9 \n
    • **children**: Number of children covered by health insurance / Number of dependents' \n
    • **smoker**: Smoking \n
    • **region**: The beneficiary's residential area in the US, northeast, southeast, southwest, northwest. \n
    • **charges**: Individual medical costs billed by health insurance. \n
''')
st.dataframe(df)

st.subheader('Summary Statistics')
st.write(df.describe())

st.header('1. Distribution of charges')
st.write("First, let's look at the distribution of charges. This will help us to know how much patients spend on treatment on average.")

charges_option = st.selectbox(
    "Select Option to View",
    ("Distribution of Charges of All Patients", "Distribution of Charges by Smokers", "Distribution of Charges by Gender")
)
if charges_option == 'Distribution of Charges of All Patients':
    plt.figure(figsize=(12, 5))
    sns.histplot(data=df, x='charges', palette='gist_earth', edgecolor='black', kde=True)
    plt.title('Distribution of Charges Across All Patients')
    plt.xlabel('Charge')
    plt.ylabel('Count')
    fig = plt.gcf()
    st.pyplot(fig)

elif charges_option == 'Distribution of Charges by Smokers':
    plt.figure(figsize=(12, 5))
    sns.boxplot(data=df, x='smoker', y='charges', palette={'yes': 'red', 'no': 'pink'})
    plt.title('Boxplot of Charges by Smoking Status')
    plt.ylabel('Charges')
    fig = plt.gcf()
    st.pyplot(fig)

    st.write('Smoking patients spend about 4 times more on treatment! However, I think there might be a larger number of non-smoking patients. I will check later.')

elif charges_option == 'Distribution of Charges by Gender':
    plt.figure(figsize=(12, 5))
    sns.boxplot(data=df, x='sex', y='charges', palette={'male': 'purple', 'female': 'violet'})
    plt.title('Boxplot of Charges by Gender')
    plt.ylabel('Charges')
    fig = plt.gcf()
    st.pyplot(fig)

    st.write("""
        On average, men spend about 1.6 times more than women on insurance. Interestingly, a larger chunk of men fall between the Q2 and Q3 range, but the top spender is actually a woman 😱 so while men generally spend more, women aren’t out of the high-cost game either.
    """)

st.header('2. Smokers')
st.write('Next, we will investigate smoking in more detail')

smoking_option = st.selectbox(
    "Select Option to View",
    ("Smoking by Gender", "Smoking by Age", "Smoking and BMI", "Smokers by With or Without Children")
)
if smoking_option == "Smoking by Gender":
    plt.figure(figsize=(8,5))
    smoking_gender = df.groupby(['sex', 'smoker']).size().reset_index(name='count')
    sns.barplot(data=smoking_gender, x='sex', y='count', hue='smoker', palette='gist_heat', edgecolor='black')
    plt.title('Smoking Status by Gender')
    plt.xlabel('Gender')
    plt.ylabel('Number of Smokers')
    plt.legend(title='Smoker')
    plt.xticks(rotation=0)
    fig = plt.gcf()
    st.pyplot(fig)

    st.write("It is evident that the number of male smokers is higher than female smokers, while female non-smokers slightly outnumber male non-smokers. This suggests a gender-based disparity in smoking habits, with males showing a higher tendency to smoke in this dataset. As shown above in the distribution of charges by gender, men tend to spend more on insurance than women, due to the impact of smoking. And yes...there are more non-smokers than smokers in this dataset!")

elif smoking_option == "Smoking by Age":
    plt.figure(figsize=(8, 5))
    df['age_group'] = df['age'].apply(lambda x: '<30' if x < 30 else '≥30')
    age_gender = df[df['smoker'] == 'yes'].groupby(['age_group', 'sex']).size().reset_index(name='count')
    sns.barplot(data=age_gender, x='age_group', y='count', hue='sex', palette='gist_heat', edgecolor='black')
    plt.title('Smokers by Age Group')
    plt.xlabel('Age Group')
    plt.ylabel('Number of Smokers')
    plt.legend(title='Gender')
    plt.xticks(rotation=0)
    fig = plt.gcf()
    st.pyplot(fig)

    st.write("""
        Here’s something that doesn’t surprise me though, older patients (30 and above) are way more likely to be smokers than those under 30. The bar chart shows a clear tilt: the number of smokers jumps noticeably in the ≥30 age group, while the <30 group has far fewer lighting up.
        What’s interesting, though, is not just the difference in counts, but what it might say about lifestyle habits evolving over time. Maybe older patients started smoking in a different social era, or maybe stress, life responsibilities, or long-term habits play a role. Either way, the age divide in smoking behavior is pretty pronounced here. 
    """)
    st.write("""
        Looking at the summary statistics, I noticed that the youngest customer purchasing insurance is 18 years old. How does smoking affect the cost of treatment at such a young age?
    """)

    plt.figure(figsize=(8,5))
    young_customers = df[df['age'] == 18].groupby(['smoker', 'sex']).size().reset_index(name='count')
    sns.barplot(data=young_customers, x='smoker', y='count', hue='sex', palette='gist_heat', edgecolor='black')
    plt.title('18-Year-Olds: Smokers vs Non-Smokers by Gender')
    plt.xlabel('Smoking Status')
    plt.ylabel('Count')
    plt.legend(title='Gender')
    plt.xticks(rotation=0)
    fig = plt.gcf()
    st.pyplot(fig)

    st.write("""
        Oh. I was expecting this to look a little different; 18 years is a really young age. Let's see how this affects their insurance charges.
    """)

    young_customers = df[df['age'] == 18]

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)

    sns.boxplot(data=young_customers[young_customers['smoker'] == 'no'],
                x='sex', y='charges', ax=axes[0])
    axes[0].set_title('Non-Smokers (Age 18)')
    axes[0].set_xlabel('Gender')
    axes[0].set_ylabel('Charges')

    sns.boxplot(data=young_customers[young_customers['smoker'] == 'yes'],
                x='sex', y='charges', ax=axes[1])
    axes[1].set_title('Smokers (Age 18)')
    axes[1].set_xlabel('Gender')
    axes[1].set_ylabel('')

    fig = plt.gcf()
    st.pyplot(fig)

    st.write("""
        As we can see, even at the age of 18 smokers spend much more on treatment than non-smokers. There are quite a number of outliers for female non-smokers, but I think that could be due to unforseen circumstances such as serious diseases or accidents.
    """)

elif smoking_option == "Smoking and BMI":
    plt.figure(figsize=(8, 5))
    df['bmi_group'] = df['bmi'].apply(lambda x: '<30' if x < 30 else '>=30')
    bmi_gender = df[df['smoker'] == 'yes'].groupby(['bmi_group', 'sex']).size().reset_index(name='count')
    sns.barplot(data=bmi_gender, x='bmi_group', y='count', hue='sex', palette='gist_heat', edgecolor='black')
    plt.title('Smokers by BMI Group')
    plt.xlabel('BMI Group')
    plt.ylabel('Number of Smokers')
    plt.legend(title='Gender')
    plt.xticks(rotation=0)
    fig = plt.gcf()
    st.pyplot(fig)

    st.write("""
        I did a quick search and according to Google, obesity occurs when BMI is >= 30 hence the label in the chart. For men, it is apparent that most men who are overweight are smokers. However for women, those non-obese have a higher number of smokers than obese women. I'm surprised that smoking and BMI did not have such a correlation...but I guess it's a sign for me to explore more!  
    """)

elif smoking_option == "Smokers by With or Without Children":
    plt.figure(figsize=(8, 5))

    plt.figure(figsize=(8, 5))
    df['children_group'] = df['children'].apply(lambda x: 'no children' if x == 0 else 'have children')
    children_gender = df[df['smoker'] == 'yes'].groupby(['children_group', 'sex']).size().reset_index(name='count')
    sns.barplot(data=children_gender, x='children_group', y='count', hue='sex', palette='gist_heat', edgecolor='black')
    plt.title('Smokers by With or Without Children')
    plt.xlabel('Children Group')
    plt.ylabel('Number of Smokers')
    plt.legend(title='Gender')
    plt.xticks(rotation=0)
    fig = plt.gcf()
    st.pyplot(fig)

    st.write("""
        Interesting find! Most smokers in this dataset actually have children. Could be that parenting isn’t easy (not that I’d know firsthand 🤷🏻‍♀️). But it’s a pattern worth noting in the data.
    """)

st.header("3. BMI")
bmi_option = st.selectbox(
    "Select Option to View",
    ("Distribution of BMI of All Patients", "Distribution of Charges by Patients Above and Below 30 BMI", "Scatterplot of BMI and charges")
)

if bmi_option == "Distribution of BMI of All Patients":
    plt.figure(figsize=(12,5))
    sns.histplot(data=df['bmi'], kde=True, stat='probability', bins=30, color='blue', edgecolor='black')
    plt.title('Probability Distribution of BMI Across All Patients')
    plt.xlabel('BMI')
    plt.ylabel('Probability')
    plt.yticks(np.arange(0,0.1,0.01))
    fig = plt.gcf()
    st.pyplot(fig)

    st.write("""
        Now that's one gorgeus distribution! From the histogram we can tell the average BMI seems to be 30, which was already proven from my mini Google search. Now, let's look at the distribution of costs between patients that are above and below 30 BMI.
    """)

elif bmi_option == "Distribution of Charges by Patients Above and Below 30 BMI":
    plt.figure(figsize=(12,5))

    plt.subplot(1,2,1)
    sns.histplot(data=df[(df.bmi >= 30)]['charges'], kde=True, stat='probability', edgecolor='black', color='purple')
    plt.title('Distribution of Charges of Patients Above 30 BMI')
    plt.xlabel('Charges')
    plt.ylabel('Probability')

    plt.subplot(1,2,2)
    sns.histplot(data=df[(df.bmi < 30)]['charges'], kde=True, stat='probability', edgecolor='black', color='pink')
    plt.title('Distribution of Charges of Patients Below 30 BMI')
    plt.xlabel('Charges')
    plt.ylabel('Probability')

    fig = plt.gcf()
    st.pyplot(fig)

    st.write("Patients with a BMI over 30 spend more on treatment.")

elif bmi_option == "Scatterplot of BMI and charges":
    plt.figure(figsize=(12,5))
    sns.scatterplot(data=df, x='bmi',y='charges',hue='smoker', alpha=0.7, palette='magma')
    sns.regplot(data=df[df['smoker'] == 'no'], x='bmi', y='charges', scatter=False, color='red', label='Non-smoker trend')  
    sns.regplot(data=df[df['smoker'] == 'yes'], x='bmi', y='charges', scatter=False, color='purple', label='Smoker trend')  
    plt.title('BMI vs Charges')
    plt.xlabel('BMI')
    plt.ylabel('Charges')
    plt.legend()
    fig = plt.gcf()
    st.pyplot(fig)

st.header("4. Region")
st.write("""
    Now, let’s shift focus and explore how different regions are represented in the dataset. Maybe where you live has more influence on charges than you’d think!
    """)
region_option = st.selectbox(
    "Select Option to View",
    ("Number of Patients by Region","Number of Patients Above and Below 30 BMI by Region","Smokers and Non-Smokers by Region")
)

if region_option == "Number of Patients by Region":
    plt.figure(figsize=(8,5))
    sns.countplot(df, x='region', edgecolor='black', palette='CMRmap')
    plt.ylabel("Count")
    plt.xlabel("Region")
    plt.title("Number of Patients by Region")
    fig = plt.gcf()
    st.pyplot(fig)

    st.write("Most patients come from the southeast region of the USA, but the difference in patients from the other 3 regions are pretty much miniscule.")

elif region_option == "Number of Patients Above and Below 30 BMI by Region":
    plt.figure(figsize=(8,5))

    plt.subplot(1,2,1)
    sns.countplot(df[df['bmi']>=30], x='region', edgecolor='black', palette='CMRmap')
    plt.ylabel("Count")
    plt.xlabel("Region")
    plt.xticks(rotation=45)
    plt.title("Number of Patients Above 30 BMI by Region")

    plt.subplot(1,2,2)
    sns.countplot(df[df['bmi']<30], x='region', edgecolor='black', palette='CMRmap')
    plt.ylabel("Count")
    plt.xlabel("Region")
    plt.xticks(rotation=45)
    plt.title("Number of Patients Below 30 BMI by Region")

    plt.tight_layout(pad=2)
    fig = plt.gcf()
    st.pyplot(fig)

    st.write("The most obese region in the USA is the southeast region, while the least obese is the northeast region. That explains why a lot of patients came from the southeast.")

elif region_option == "Smokers and Non-Smokers by Region":
    plt.figure(figsize=(8,5))

    plt.subplot(1,2,1)
    sns.countplot(df[df['smoker'] == 'yes'], x='region', edgecolor='black', palette='CMRmap')
    plt.ylabel("Count")
    plt.xlabel("Region")
    plt.xticks(rotation=45)
    plt.title("Number of Smokers by Region")

    plt.subplot(1,2,2)
    sns.countplot(df[df['smoker'] == 'no'], x='region', edgecolor='black', palette='CMRmap')
    plt.ylabel("Count")
    plt.xlabel("Region")
    plt.xticks(rotation=45)
    plt.title("Number of Non-Smokers by Region")

    plt.tight_layout(pad=2)
    fig = plt.gcf()
    st.pyplot(fig)

    st.write("""
        How interesting! The southeast region has both the highest number of smokers and non-smokers. Talk about balance.
    """)

st.header("5. Children")
st.write("Almoooost there 😮‍💨 the last column I want to explore is the children column.")
plt.figure(figsize=(8,5))
sns.countplot(df, x='children', edgecolor='black', palette='crest')
plt.title("Number of Children")
plt.ylabel("Count")
fig = plt.gcf()
st.pyplot(fig)
st.write("""
    Most of the patients have no children. Really impressive for those parents with 4 to 5 kids! Children are happiness :D
    """)

st.divider()

st.write("""
        Ok that's all for now, I would like to explore more but in the future. This is my first time doing a EDA and presenting using Streamlit so I would appreciate any feedback >_< Stay healthy and don't smoke so you don't have to pay bomb for your insurance!
    """)

#Sidebar content

rf_model = joblib.load('model.joblib')

st.sidebar.link_button("Model Source Code", "https://colab.research.google.com/drive/1dqucfcYzrVtOdtZ5InbXi1iF3_h6EduA?usp=sharing")
st.sidebar.title("Input Patient Info")
st.sidebar.markdown("<br>", unsafe_allow_html=True)
age = st.sidebar.slider('Age', 18, 100, 30)
sex = st.sidebar.radio("Sex",["male","female"])
bmi = st.sidebar.number_input('BMI', min_value=10.0, max_value=50.0, value=25.0, step=0.1)
children = st.sidebar.number_input('Number of Children', value=0, step=1)
smoker = st.sidebar.radio("Smoker",["yes","no"])
region = st.sidebar.selectbox('Region', ['southeast', 'southwest', 'northeast', 'northwest'])

input_dict = {
    'age': [age],
    'sex': [sex],
    'bmi': [bmi],
    'children': [children],
    'smoker': [smoker],
    'region': [region]
}

input_df = pd.DataFrame(input_dict)
predicted_cost = rf_model.predict(input_df)[0]

st.sidebar.subheader("Patient Profile")
st.sidebar.info(f"""
    Age: {age} \n
    Sex: {sex} \n
    BMI: {bmi:,.2f} \n
    Number of Children: {children} \n
    Smoker: {smoker} \n
    Region: {region} 
    """)

st.sidebar.subheader("Predicted Insurance Cost")
st.sidebar.write(f"💰 Estimated charges: **${predicted_cost:,.2f}**")

