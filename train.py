import csv
import math
from pathlib import Path
from model import predict_price, save_parameters


DATA_FILE = Path(__file__).with_name("data.csv")

# Hyperparameters: settings we choose before learning
MILEAGE_SCALE = 100000
LEARNING_RATE = 0.1
TOLERANCE = 0.000001
MAX_ITERATIONS = 100000


# STEP 1: Collect historical car prices
def load_car_data():
	cars = []

	with open(DATA_FILE, "r") as file:
		reader = csv.DictReader(file)

		for row in reader:
			mileage = float(row["km"])
			actual_price = float(row["price"])

			if not math.isfinite(mileage) or mileage < 0:
				raise ValueError("Invalid mileage in dataset")

			if not math.isfinite(actual_price) or actual_price < 0:
				raise ValueError("Invalid price in dataset")

			cars.append((mileage, actual_price))

	if not cars:
		raise ValueError("Dataset is empty")

	return cars


# STEP 2: Make mileage numbers manageable
def scale_car_data(cars):
	scaled_cars = []

	for mileage, actual_price in cars:
		scaled_mileage = mileage / MILEAGE_SCALE
		scaled_cars.append((scaled_mileage, actual_price))

	return scaled_cars


# STEP 3: Predict prices and measure our mistakes
def calculate_price_differences(cars, theta0, theta1):
	price_differences = []

	for mileage, actual_price in cars:
		predicted_price = predict_price(
			mileage, theta0, theta1
		)

		price_difference = predicted_price - actual_price

		price_differences.append(price_difference)

	return price_differences


# STEP 4: Judge our overall performance
# Square the misses and calculate their average
# This is the mean squared error (MSE): no 1/2 factor, so
# sqrt(score) reads directly as the typical miss in euros
def calculate_performance_score(price_differences):
	total_squared_error = 0

	for price_difference in price_differences:
		squared_error = price_difference ** 2
		total_squared_error += squared_error

	num_cars = len(price_differences)

	return total_squared_error / num_cars


# STEP 5: Decide how to correct the height and tilt
# This is our gradient descent calculation
def calculate_adjustments(cars, price_differences):
	total_price_difference = 0
	total_weighted_difference = 0

	num_cars = len(cars)

	for i in range(num_cars):
		scaled_mileage, actual_price = cars[i]
		price_difference = price_differences[i]

		# Information needed to adjust the height
		total_price_difference += price_difference

		# Information needed to adjust the tilt
		total_weighted_difference += (
			price_difference * scaled_mileage
		)

	# tmp_theta0 (height_adjustment): how much to move the line up or down
	tmp_theta0 = LEARNING_RATE * (
		total_price_difference / num_cars
	)

	# tmp_theta1 (tilt_adjustment): how much to change the slope
	tmp_theta1 = LEARNING_RATE * (
		total_weighted_difference / num_cars
	)

	return tmp_theta0, tmp_theta1


# STEP 6: Learn through repeated adjustments
def train_model(cars):

	# Start without any knowledge
	theta0 = 0.0
	scaled_theta1 = 0.0

	for iteration in range(1, MAX_ITERATIONS + 1):

		# Measure our mistakes
		price_differences = calculate_price_differences(
			cars, theta0, scaled_theta1
		)

		# Judge our performance
		performance_score = calculate_performance_score(
			price_differences
		)

		if not math.isfinite(performance_score):
			raise ValueError("Training is diverging")

		# Decide how to correct our predictions
		# tmp_theta0 = height_adjustment, tmp_theta1 = tilt_adjustment
		tmp_theta0, tmp_theta1 = (
			calculate_adjustments(cars, price_differences)
		)

		# Observe our learning progress
		if iteration == 1 or iteration % 100 == 0:
			print(
				f"Iteration {iteration}: "
				f"Score = {performance_score:.2f}"
			)

		# Check whether meaningful adjustments remain
		if (
			abs(tmp_theta0) < TOLERANCE
			and abs(tmp_theta1) < TOLERANCE
		):
			print(f"Converged at iteration {iteration}")
			return theta0, scaled_theta1

		# Adjust both parameters simultaneously
		theta0, scaled_theta1 = (
			theta0 - tmp_theta0,
			scaled_theta1 - tmp_theta1
		)

	# Reaching this line means we never converged
	raise ValueError("Training did not converge")


# Our complete learning story
def main():
	try:
		# Collect historical experience
		cars = load_car_data()

		# Make mileage manageable
		scaled_cars = scale_car_data(cars)

		# Learn from our mistakes
		theta0, scaled_theta1 = train_model(scaled_cars)

		# Convert the slope back to price change per km
		theta1 = scaled_theta1 / MILEAGE_SCALE

		# Assess our final performance
		price_differences = calculate_price_differences(
			cars, theta0, theta1
		)

		performance_score = calculate_performance_score(
			price_differences
		)

		# Remember what we have learned
		save_parameters(theta0, theta1)

		print("\nTraining complete")
		print(f"Number of cars: {len(cars)}")
		print(f"Theta0: {theta0:.8f}")
		print(f"Theta1: {theta1:.8f}")
		print(f"Final score: {performance_score:.2f}")

	except (OSError, ValueError, KeyError) as error:
		print(f"Training failed: {error}")


if __name__ == "__main__":
	main()
