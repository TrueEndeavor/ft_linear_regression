import math
from model import predict_price, load_parameters

# No real car has driven this far.
MAX_MILEAGE = 1_000_000


def main():
	try:
		# Retrieve what we have learned.
		theta0, theta1 = load_parameters()

		# Ask the customer for the car's mileage.
		mileage = float(input("Enter car mileage (km): "))

		# Check that the mileage is valid.
		if not math.isfinite(mileage) or mileage < 0:
			print("Please enter a valid non-negative mileage.")
			return

		if mileage > MAX_MILEAGE:
			print(f"Mileage above {MAX_MILEAGE} km is not realistic.")
			return

		# Apply our learned prediction rule.
		predicted_price = predict_price(
			mileage, theta0, theta1
		)

		# Past a certain mileage, the straight line goes below zero.
		if predicted_price < 0:
			print("This car is too worn out: estimated value is about 0 euros.")
			return

		# Give the customer our price estimation.
		print(f"Estimated price: {predicted_price:.2f} euros")

	except ValueError:
		print("Invalid numeric input or saved parameters.")

	except (OSError, KeyError, TypeError) as error:
		print(f"Prediction failed: {error}")

	except (EOFError, KeyboardInterrupt):
		print("\nPrediction cancelled.")


if __name__ == "__main__":
	main()
