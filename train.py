import csv
import math
from model import predict_price, save_parameters

# Settings we choose before learning
LEARNING_RATE = 0.1
MAX_STEPS = 100000
TINY = 0.000001

# Measure mileage in hundred-thousands of km: 240,000 km becomes 2.4
# Small numbers keep the corrections small, so training does not explode
KM_UNIT = 100000


def read_data(file_name):
	kms = []
	prices = []
	with open(file_name, "r") as file:
		reader = csv.reader(file)
		next(reader)  # skip the header line: km,price
		for row in reader:
			kms.append(float(row[0]))
			prices.append(float(row[1]))
	return kms, prices


def main():
	# 1. Read the cars we already know
	try:
		kms, prices = read_data("data.csv")
	except (OSError, ValueError, IndexError, StopIteration) as error:
		print(f"Could not read data.csv: {error}")
		return

	m = len(kms)
	if m == 0:
		print("data.csv has no cars")
		return

	# 2. Change the unit: 240,000 km becomes 2.4
	small_kms = []
	for km in kms:
		small_kms.append(km / KM_UNIT)

	# 3. Before learning, we know nothing
	theta0 = 0.0
	theta1 = 0.0
	learned = False

	# 4. Guess, measure the misses, correct, repeat
	for step in range(MAX_STEPS):
		sum_miss = 0.0
		sum_miss_km = 0.0
		for i in range(m):
			miss = predict_price(small_kms[i], theta0, theta1) - prices[i]
			sum_miss += miss
			sum_miss_km += miss * small_kms[i]

		# The subject's formulas
		tmp_theta0 = LEARNING_RATE * sum_miss / m
		tmp_theta1 = LEARNING_RATE * sum_miss_km / m

		# Both tmps were computed from the same misses,
		# so theta0 and theta1 are updated simultaneously
		theta0 = theta0 - tmp_theta0
		theta1 = theta1 - tmp_theta1

		if step % 200 == 0:
			print(f"step {step}: theta0 = {theta0:.2f}, theta1 = {theta1:.2f}")

		# Stop when the corrections become tiny
		if abs(tmp_theta0) < TINY and abs(tmp_theta1) < TINY:
			print(f"Learned in {step + 1} steps")
			learned = True
			break

	if not math.isfinite(theta0) or not math.isfinite(theta1):
		print("Training exploded: try a smaller learning rate")
		return
	if not learned:
		print("Warning: stopped before the corrections became tiny")

	# 5. Back to real km: theta1 was "price per 100,000 km"
	# theta0 stays the same, the price at 0 km is the same in any unit
	theta1 = theta1 / KM_UNIT

	# How wrong are we now? Average of the squared misses (MSE)
	total = 0.0
	for i in range(m):
		miss = predict_price(kms[i], theta0, theta1) - prices[i]
		total += miss * miss
	mse = total / m

	# 6. Remember what we learned
	try:
		save_parameters(theta0, theta1)
	except OSError as error:
		print(f"Could not save parameters: {error}")
		return

	print(f"theta0 = {theta0}")
	print(f"theta1 = {theta1}")
	print(f"Average squared miss (MSE): {mse:.2f}")
	print(f"Typical miss: about {math.sqrt(mse):.0f} euros")


if __name__ == "__main__":
	main()
