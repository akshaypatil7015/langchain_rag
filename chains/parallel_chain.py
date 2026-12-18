from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel


load_dotenv()

model = ChatOpenAI(model_name="gpt-5.4")

text ="""
Machine Learning: A Complete Guide
Machine Learning (ML) is a branch of Artificial Intelligence that enables computers to learn patterns from data and use those patterns to make predictions or decisions, without explicitly programming every rule.

I'll explain it from the fundamentals to algorithms, model building, evaluation, and real-world projects, using simple examples and practical Python code.
1. What is Machine Learning?
Imagine you work for an e-commerce company and need to predict how many laptops the company will sell next month.

You have historical data containing:
- Previous sales
- Product prices
- Discounts
- Festival periods
- Marketing campaigns
- Customer demand
Instead of writing hundreds of rules manually, you provide historical data to a machine learning algorithm. It learns patterns from the data and uses those patterns to predict future sales.

For example, the trained model might predict that the company will sell 1,200 laptops next month. That prediction is not guaranteed to be correct; its reliability depends on data quality, the model, and changing business conditions.
Traditional programming vs. Machine Learning
Traditional programming	Machine Learning
Humans write explicit rules.	The algorithm learns patterns from examples.
Input + rules → output	Input data + known outcomes → trained model
Best when rules are clear and stable	Useful when patterns are complex or difficult to define manually
Example: Calculate GST using a formula	Example: Predict house prices from historical sales

Machine learning does not eliminate programming. We still write code to collect, clean, prepare, train, evaluate, and use the model.

Types of Machine Learning
There are three major learning approaches you should understand first.

1. Supervised Learning

The model learns from examples where the correct answer is already known.
- Classification: Predict a category, such as spam or not spam.
- Regression: Predict a numerical value, such as a car's price.
Example: Predict whether a customer will default on a loan.

2. Unsupervised Learning

The model finds patterns or groups in data without predefined target labels.
- Clustering: Group similar customers.
- Dimensionality reduction: Reduce the number of variables while preserving useful information.
- Association rules: Discover items frequently purchased together.
Example: Segment customers based on their purchasing behavior.

3. Reinforcement Learning

An agent learns by taking actions, receiving rewards or penalties, and improving its strategy over time.
Example: Train a robot to navigate an environment or an agent to play a game.

Compare the three approaches
Feature	Supervised	Unsupervised	Reinforcement
Learning signal	Known target labels	No target labels	Rewards and penalties
Main objective	Predict outcomes	Discover structure	Learn a strategy
Example algorithms	Random Forest, XGBoost	K-Means, PCA	Q-learning
Typical use	Price prediction	Customer segmentation	Robotics and control

There are also other approaches, including semi-supervised and self-supervised learning, which are particularly relevant to modern AI.
4. Important Machine Learning terminology
Consider this small used-car dataset.
Age (years)	Mileage (km)	Fuel type	Price (₹ lakh)
2	15,000	Petrol	8.0
4	35,000	Diesel	6.5
6	60,000	Petrol	4.2
8	85,000	Diesel	3.0

Features (X): The input variables used to make a prediction.

Here, age, mileage and fuel type are features.

Target (y): The value the model is trained to predict.

Here, the target is the car's price.

Training data: The data used to learn model parameters.

Test data: Unseen data used to estimate how well the model generalizes.

Algorithm: The learning method, such as Linear Regression or Random Forest.

Model: The result of training an algorithm on data.

Parameters: Values learned during training, such as coefficients in Linear Regression.

Hyperparameters: Settings chosen before or during model selection, such as the number of trees in a Random Forest.

Prediction: The model's estimated answer for a new input.

A simple way to remember the difference:
- Algorithm = learning method.
- Model = trained result.
- Features = inputs.
- Target = expected output.
- Hyperparameters = settings that control learning.
5. Major Machine Learning algorithms
A. Regression algorithms
Used when the target is a numerical value.
Linear Regression

Predicts a continuous value by learning a linear relationship between features and the target.

Example: Predict house prices based on area and number of bedrooms.

Decision Tree Regressor

Makes predictions by splitting data into groups based on feature conditions.

Example: Estimate car prices using age, mileage, and brand.


Random Forest Regressor

Combines predictions from multiple decision trees to improve robustness and reduce variance.

Example: Predict product demand.


XGBoost Regressor

Builds trees sequentially, with later trees learning to improve the errors made by earlier ones.

Example: Predict used-car prices or customer spending.


B. Classification algorithms
Used when the target is a category.
- Logistic Regression: Predicts class probabilities, often for binary classification.
- Decision Tree Classifier: Makes class predictions using feature-based rules.
- Random Forest Classifier: Combines multiple trees to classify records.
- Support Vector Machine (SVM): Finds a decision boundary that separates classes.
- K-Nearest Neighbors (KNN): Predicts a class based on nearby training examples.
- Naive Bayes: Uses Bayes' theorem with simplifying assumptions about feature probabilities.
- XGBoost Classifier: Uses gradient-boosted trees for classification tasks.
Example: Predict whether a customer will churn: Yes or No.
C. Clustering and dimensionality reduction
Algorithm	Purpose	Example
K-Means	Groups similar data points	Customer segmentation
Hierarchical Clustering	Builds a hierarchy of clusters	Group products by similarity
DBSCAN	Finds density-based clusters and noise	Identify geographic customer clusters
PCA	Reduces feature dimensionality	Compress many correlated variables

D. Time-series forecasting
Time-series models predict future values using observations ordered over time.
- ARIMA: Models autocorrelation and differenced time-series behavior.
- SARIMA: Extends ARIMA to handle seasonal patterns.
- Exponential Smoothing: Models level, trend and potentially seasonality.
- Tree-based models: Random Forest and XGBoost can forecast using lag, calendar and rolling features.
For your demand forecasting example, ARIMA/SARIMA and XGBoost are two approaches worth comparing, provided validation respects the time order.
6. Feature engineering and preprocessing
A good ML model depends heavily on the quality of its input data.

Feature engineering means creating or transforming input variables to help the model learn useful patterns.

Suppose you want to predict used-car prices.

Original features:
- Purchase year
- Current year
- Odometer reading
- Fuel type
You could engineer:
- car_age = current_year - purchase_year
- mileage_per_year = odometer_reading / max(car_age, 1)
- is_automatic = 1 if the transmission is automatic, otherwise 0
Common preprocessing techniques include:
Problem	Common technique
Missing numerical values	Median or mean imputation
Missing categorical values	Most frequent category or an explicit missing category
Categorical features	One-hot encoding or suitable categorical encoding
Different feature scales	Standardization or normalization when needed
Outliers	Investigate, correct errors, cap, transform, or use robust methods
Imbalanced classes	Class weights, resampling, or threshold adjustment
Too many features	Feature selection or dimensionality reduction

Not every algorithm requires every preprocessing step. For example, tree-based models generally do not need standardization, whereas distance-based methods such as KNN often benefit from it.

Important: Fit preprocessing transformations on the training data only, then apply the fitted transformations to validation and test data. This prevents data leakage.
7. Training, validation and testing
Suppose you have 10,000 historical records.

You might split them as follows:

Training set — 70%

Used to fit the model.



Validation set — 15%

Used to compare models and tune hyperparameters.



Test set — 15%

Used for final evaluation after model selection.



These percentages are illustrative, not mandatory. For time-series forecasting, you normally split data chronologically rather than randomly. For example, train on earlier months, validate on subsequent months, and test on the most recent period.
What happens during training?
The model compares its predictions with the known target values and adjusts its learned parameters according to its training algorithm and objective.

For example:
- Actual car price = ₹8 lakh
- Predicted car price = ₹7 lakh
- Prediction error = ₹1 lakh
The algorithm uses an appropriate learning procedure to reduce its loss on the training data.

The goal is not simply to memorize historical records. It is to learn patterns that generalize to unseen data.
8. Model evaluation metrics
The correct evaluation metric depends on the problem.
Regression metrics
Suppose you predict house prices.
Metric	What it tells you
MAE	Average absolute prediction error
MSE	Average squared error; penalizes larger errors more heavily
RMSE	Square root of MSE; expressed in the target's units
R²	How well the model explains variation relative to predicting the target mean
MAPE	Average absolute percentage error, with limitations when actual values are zero or near zero

For demand forecasting, RMSE and MAPE are commonly used, but you should also consider the business cost of overforecasting versus underforecasting.
Classification metrics
Suppose you predict customer churn.
Metric	Meaning
Accuracy	Fraction of predictions that are correct
Precision	Of predicted positive cases, how many are actually positive?
Recall	Of actual positive cases, how many did the model identify?
F1-score	Harmonic mean of precision and recall
ROC-AUC	Measures how well the model ranks positive cases above negative cases across classification thresholds

"""

prompt1 = PromptTemplate(
    template= 'generate short and simple notes from the following text. \n {text}',
    input_variables=['text']
)

prompt2 = PromptTemplate(
    template = "generate 5 short questions answers from the following text. \n {text}",
    input_variables=['text']
)

prompt3 = PromptTemplate(
    template = """
    merge the provided notes and quiz into the single document.
    \n notes -> {notes} and quiz -> {quiz}
    """,
    input_variables=['notes','quiz']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    'notes': prompt1 | model | parser,
    'quiz': prompt2 | model | parser
})

merged_chain = prompt3 | model | parser

chain = parallel_chain | merged_chain

result = chain.invoke({'text':text})

print(result)