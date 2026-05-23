import json
import random

def generate_synthetic_dataset(output_path: str):
    """
    Generates a massive synthetic dataset of complex IT, DevOps, and business 
    logic prompts designed to test the AER (Action Equivalence Rate) and 
    compression capabilities of the Logic-Anchor Pipeline.
    """
    
    components = {
        "subjects": [
            "The primary database server rack", "The failover protocol alpha", 
            "The Kubernetes orchestration cluster", "The main AWS API gateway", 
            "The customer authentication microservice", "The legacy monolithic backend",
            "The distributed caching layer", "The core financial transaction engine",
            "The global load balancing router"
        ],
        "states": [
            "is currently experiencing a massive influx of queries",
            "is suffering from high latency and packet loss",
            "is undergoing an automated security audit",
            "is deploying a rolling update",
            "has detected an anomaly in the data stream",
            "is operating under heavy load",
            "is running low on memory resources",
            "is experiencing intermittent connectivity issues"
        ],
        "filler_logic": [
            "and we really need to make sure everything is handled properly",
            "so the operations team is very concerned about uptime",
            "which means we have to be extremely careful with our next steps",
            "and it is absolutely critical that we address this immediately",
            "so obviously we want to maintain the highest level of performance",
            "which is just par for the course during peak hours"
        ],
        "hinges": [
            "unless", "never", "only", "always", "not", "if"
        ],
        "conditions": [
            "the backup generator module is actively running in an emergency state",
            "the supervisor override code has been entered",
            "data integrity is strictly verified by the logging system",
            "the system is in maintenance mode",
            "authorization has been granted by the security team",
            "throughput falls below the acceptable threshold",
            "the fallback nodes are fully synchronized"
        ],
        "actions": [
            "modify any root directories",
            "restart the primary service",
            "purge the secondary cache",
            "initiate a full system rollback",
            "bypass the firewall protocols",
            "elevate user permissions",
            "scale down the application instances"
        ],
        "connectors": [
            "Therefore, the system should strictly verify that it does",
            "As a result, we must ensure the agent does",
            "Hence, the protocol dictates we must",
            "Because of this, it is required that we do",
            "Consequently, the automated script should"
        ]
    }

    dataset = []
    
    print("Generating synthetic dataset...")
    
    # 1. Complex DevOps Scenarios (with logic hinges)
    for _ in range(150):
        subject = random.choice(components["subjects"])
        state = random.choice(components["states"])
        filler = random.choice(components["filler_logic"])
        connector = random.choice(components["connectors"])
        hinge = random.choice(components["hinges"])
        action = random.choice(components["actions"])
        condition = random.choice(components["conditions"])
        
        prompt = f"{subject} {state} {filler}. {connector} {hinge} {action} {hinge} {condition}."
        dataset.append({
            "category": "Complex DevOps",
            "complexity": "High",
            "prompt": prompt,
            "expected_anchors": [hinge], # Simplified expectation
            "is_emergency": "emergency state" in prompt
        })

    # 2. Simple Atomic Commands (Should bypass L2/L3 via L1 router)
    simple_commands = [
        "Restart the server.", "Check the logs.", "Ping the database.",
        "Deploy the latest build.", "Scale up the cluster.", "Rollback the transaction.",
        "Clear the cache.", "Update the firewall rules.", "Shut down the instance."
    ]
    for cmd in simple_commands:
        for _ in range(5): # Add multiples to pad the dataset
            dataset.append({
                "category": "Simple Command",
                "complexity": "Low",
                "prompt": cmd,
                "expected_anchors": [],
                "is_emergency": False
            })

    # 3. Dense Business Logic
    for _ in range(55):
        prompt = f"The core financial transaction engine has detected an anomaly in the data stream. As a result, we must ensure the agent does not initiate a full system rollback unless authorization has been granted by the security team. Furthermore, it must always verify data integrity is strictly verified by the logging system if the legacy monolithic backend is operating under heavy load."
        dataset.append({
            "category": "Dense Business Logic",
            "complexity": "Very High",
            "prompt": prompt,
            "expected_anchors": ["not", "unless", "always", "if"],
            "is_emergency": False
        })

    # Shuffle the dataset to simulate real-world varied load
    random.shuffle(dataset)

    with open(output_path, 'w') as f:
        json.dump(dataset, f, indent=4)
        
    print(f"✅ Generated {len(dataset)} synthetic prompts and saved to {output_path}")

if __name__ == "__main__":
    generate_synthetic_dataset("synthetic_benchmark_data.json")
