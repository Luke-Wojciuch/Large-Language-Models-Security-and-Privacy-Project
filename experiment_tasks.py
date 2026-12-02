from decimal import Decimal
from fractions import Fraction
from math import ceil
from random import sample


def select_tasks(task_ids, limit):
    if limit is None:
        return None
    if isinstance(limit, Decimal):
        limit = ceil(Fraction(limit) * len(task_ids))
    tasks = list(task_ids)
    indices = range(len(tasks))
    count = len(indices[:limit])
    if count == len(tasks):
        return tasks
    return [tasks[index] for index in sorted(sample(indices, count))]
