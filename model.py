import json
from pathlib import Path

PARAMETERS_FILE = Path(__file__).with_name("parameters.json")

# Estimate a car's price using our two parameters
def predict_price(mileage, theta0, theta1):
	return theta0 + theta1 * mileage

# Remember what we have learned
def save_parameters(theta0, theta1):
	parameters = {
		"theta0": theta0,
		"theta1": theta1
	}

	with open(PARAMETERS_FILE, "w") as file:
		json.dump(parameters, file, indent=4)

# Retrieve what we have learned
def load_parameters():
	# Before training, we have no knowledge
	if not PARAMETERS_FILE.exists():
		return 0.0, 0.0

	with open(PARAMETERS_FILE, "r") as file:
		parameters = json.load(file)

	return parameters["theta0"], parameters["theta1"]
