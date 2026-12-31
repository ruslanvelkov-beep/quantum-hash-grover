from datetime import datetime

def convert(microseconds):
    return datetime.fromtimestamp(int(microseconds))

# Example usage:
print(convert('1784984423'))
