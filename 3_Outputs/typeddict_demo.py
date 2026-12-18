
"""
TypedDict Basics
- Defines expected dictionary keys and value types for IDE type hinting.
- Note: TypedDict does NOT enforce runtime validation or type conversion.
"""
from typing import TypedDict 

class Person(TypedDict): 
    name: str
    age: int 


# Valid dictionary matching the TypedDict structure
new_person: Person = {
    "name": "Shubham",
    "age": 21
}

print(new_person)



# OUTPUT 

"""
{'name': 'Shubham', 'age': 21}
"""