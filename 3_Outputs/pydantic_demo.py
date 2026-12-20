"""
Pydantic BaseModel Basics
- Enforces strict runtime type validation and automatic type coercion (e.g., "32" -> 32).
- Supports default values, Optional fields, built-in EmailStr, and Field constraints.
""" 
from typing import Optional 
from pydantic import BaseModel, EmailStr, Field 

class Student(BaseModel):
    name: str = "Shubham"
    age: Optional[int] = None
    email: EmailStr
    cgpa: float = Field(
        default=5.0,
        gt=0,
        lt=10,
        description="A decimal value representing the CGPA of the student",
    )

# 'age' passed as string "32" is automatically coerced to integer 32
new_student = {
    "age": "20",
    "email": "abc@gmail.com",
    "cgpa": 8.7,
}

student = Student(**new_student)

print("Pydantic Object:", student)
print("Attribute Access:", student.name, student.age)

# Convert back to standard Python dict or JSON string
student_dict = dict(student)
print("As Dict:", student_dict["email"])

student_json = student.model_dump_json()
print("As JSON:", student_json)




# OUTPUT
"""
Pydantic Object: name='Shubham' age=20 email='abc@gmail.com' cgpa=8.7
Attribute Access: Shubham 20
As Dict: abc@gmail.com
As JSON: {"name":"Shubham","age":20,"email":"abc@gmail.com","cgpa":8.7}
"""