# Official Code Demonstration for "A Fidelity-Gated Framework for Robust Parameter Estimation"

This repository contains a demonstration script for the F-ACE (Fidelity-Gated Analogy-Based Causal Estimation) framework, as presented in the paper: *[A Fidelity-Gated Framework for Robust Parameter Estimation in Non-Stationary Financial Markets]*.

This script showcases the superiority of the proposed **Enhanced F-ACE** model over standard benchmarks by generating a visual forecast plot (similar to Figure 5 in the paper) for the S&P 500 index. The Enhanced model uses a composite similarity metric that considers not only return distributions but also market **volatility** and **trend**.

## Sample Output

After running the script, a quantitative comparison table will be printed to the console, and a plot like the one below will be generated and saved to the `demonstration_output/` folder.



## Project Structure
.
├── README.md
├── run_demonstration.py    # Main script to run the demo
├── requirements.txt
├── .gitignore
└── face/
└── (Core F-ACE modules)


## Setup Instructions
1.  **Clone the repository:**
    ```bash
    git clone [Your-Repo-URL]
    cd F-ACE_Demonstration
    ```
2.  **Create and activate a virtual environment:**
    ```bash
    # For Windows
    python -m venv venv
    .\venv\Scripts\activate
    ```
    *Note: This project was developed and tested with Python 3.11 or 3.12.*
    
3.  **Install the required packages:**
    ```bash
    pip install -r requirements.txt
    ```

## How to Run
To run the demonstration and generate the forecast plot, simply execute the main script from your terminal:
```bash
python run_demonstration.py