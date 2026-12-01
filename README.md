ft_linear_regression — My learning notes
Approach: Asked ChatGPT to teach me through questions, one at a time. Wanted to understand the need behind the maths rather than memorise formulas.
From instinct to maths
- Darts: Drew two dartboards on paper. Compared misses. Discovered why we square errors — bigger misses matter more.
- Used cars: How do I know if a car is reasonably priced? Research similar cars, understand depreciation.
- Scatter plot: Plotted data.csv in Google Sheets. Observed a downward trend.
- Imaginary ruler: Initially wanted to connect extreme prices. Realised the line should be closer to most points.
- θ₀ (intercept): Estimated starting price. Controls height.
- θ₁ (slope): Price change per km. Controls tilt.
- Price difference: Predicted − actual price. Signed errors can cancel each other.
- Performance score (MSE): Square the misses and average them. Lower = better fit.
- Gradient descent: Correct height using average error; correct tilt using error × mileage.
- Learning rate: How cautiously to make corrections.
- Convergence: Stop when corrections become negligible.
- Scaling: Express mileage in units of 100,000 km. Convert slope back after training.
My code follows the story
File	Responsibility
data.csv	Experience
model.py	Knowledge
train.py	Learning from mistakes
parameters.json	Memory
predict.py	Applying knowledge

How I used AI
- Socratic questioning, real-world analogies and interactive experiments.
- Used Google Sheets' SLOPE() and INTERCEPT() as reference answers.
- Reviewed a friend's implementation and questioned NumPy usage.
- Defined my own terminology and architecture.
- Wrote the code in 6 steps:
  1. Collect: read data.csv, reject invalid or empty data
  2. Scale: mileage ÷ 100,000 so the numbers stay manageable
  3. Measure: predict each price, compute the misses and the MSE score
  4. Correct: tmp_theta0 and tmp_theta1 from the subject's formulas, update both simultaneously
  5. Repeat: until corrections become negligible, then convert θ1 back to price per km and save to parameters.json
  6. Predict: load parameters (0, 0 if none), validate the mileage, warn on a negative price
- Tested, debugged and reviewed with AI as a thinking partner

Key takeaway: Need → Instinct → Mathematics → Algorithm → Code → Test → Review → Prepare to explain