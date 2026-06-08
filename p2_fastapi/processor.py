from typing import Generator

from log_config import get_logger


class TransactionProcessor:

    THRESHOLD_AMOUNT = 10000

    def __init__(self):
        self.logger = get_logger("transaction_processor")

    def read_lines(
        self,
        file_obj
    ) -> Generator[str, None, None]:

        """
        Generator-based file reader.

        Legacy approach (f.readlines()):
            Time  : O(n)
            Space : O(n) — entire file loaded into memory at once

        Refactored approach (generator):
            Time  : O(n)
            Space : O(1) — one line held in memory at a time

        Reason:
            Processes one line at a time instead of
            loading the entire file into memory.
            Critical for 50GB+ log files.
        """

        for line in file_obj:
            yield line.decode("utf-8")

    def process_file(
        self,
        file_obj
    ) -> list:

        """
        Full file processing with flagging logic.

        Time  : O(n) — single pass through n lines, no nested loops
        Space : O(k) — only flagged transactions stored,
                       where k = number of ERROR lines with amount > 10000.
                       k << n in typical production logs.

        Note: Space is NOT O(1) here because flagged_users list
        grows with results. O(1) only applies to the line-reading
        step in read_lines().
        """

        flagged_users = []

        for line_number, line in enumerate(
            self.read_lines(file_obj),
            start=1
        ):

            try:

                if "ERROR" not in line:
                    continue

                parts = line.strip().split(",")

                if len(parts) < 3:
                    self.logger.warning(
                        f"Malformed line at {line_number}"
                    )
                    continue

                user_id = parts[1].strip()

                amount = float(
                    parts[2].strip()
                )

                if amount > self.THRESHOLD_AMOUNT:
                    flagged_users.append(
                        {
                            "user": user_id,
                            "amount": amount,
                            "status": "flagged"
                        }
                    )

            except ValueError:
                self.logger.error(
                    f"Invalid amount at line {line_number}"
                )

            except Exception as e:
                self.logger.exception(
                    f"Unexpected error: {e}"
                )

        self.logger.info(
            f"Total flagged users: {len(flagged_users)}"
        )

        return flagged_users