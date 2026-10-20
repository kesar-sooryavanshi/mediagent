import time
from datetime import datetime, timezone
from typing import Dict, Any, Optional

class BaseAgent:
    def __init__(self, name: str, role_description: str):
        self.name = name
        self.role_description = role_description

    def _create_execution_record(self, step_name: str, input_payload: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "agent_name": self.name,
            "step_name": step_name,
            "status": "RUNNING",
            "start_time": datetime.now(timezone.utc),
            "input_payload": input_payload,
            "output_payload": None,
            "error_message": None,
            "confidence_score": 1.0,
            "duration_ms": 0.0
        }

    def _finalize_execution_record(self, record: Dict[str, Any], output_payload: Dict[str, Any], confidence_score: float = 1.0, status: str = "COMPLETED", error_message: Optional[str] = None):
        end_time = datetime.now(timezone.utc)
        record["end_time"] = end_time
        record["duration_ms"] = round((end_time - record["start_time"]).total_seconds() * 1000, 2)
        record["status"] = status
        record["output_payload"] = output_payload
        record["confidence_score"] = confidence_score
        record["error_message"] = error_message
        return record
