import pandas as pd
from typing import Union, Any
from pathlib import Path
from src.CONFIG.loader import CONFIG, get_from_name

class CSVLoader:
    def __init__(self, name: str="HGNC") -> None:
        self.df: pd.DataFrame = self._load(name)
        self.dataset_name = name
        pass
    
    def _load(self, name) -> pd.DataFrame:
        """Load a TSV or CSV file."""
        config = get_from_name(config=CONFIG, part="datasets", name=name)
        csv_path = config.get("path")

        if csv_path is None:
            raise ValueError(f"No path in [[dataset]] {name}. Check the config.toml")

        if Path(csv_path).suffix == ".tsv":
            df = pd.read_csv(csv_path,sep="\t", low_memory=False)
        elif Path(csv_path).suffix == ".csv":
            df = pd.read_csv(csv_path, low_memory=False)
        else:
            raise ValueError(f"This class path ext should be .tsv or .csv  Yours: {csv_path}")

        self.df = df
        return df

    def check_column(self, search_column: Union[str, list]) -> bool:
        """Check whether the specified column(s) exist in the DataFrame."""
        columns = [search_column] if isinstance(search_column, str) else search_column
        
        for col in columns:
            if col not in self.df.columns:
                raise ValueError(f"{search_column} is not exists in HGNC data")

        return True

    def get_value(
            self, 
            search_column: str,
            search_value: str,
            return_column: str
            ) -> Any:
        """Return values from return_column where search_column matches search_value."""
        self.check_column([search_column, return_column])
        df = self.df.set_index(search_column)
        value = df.at[search_value, return_column]
        return value

    def get_values(
            self,
            search_column: str,
            search_values: list[str],
            return_column: str
            ) -> list[Any]:
        self.check_column([search_column, return_column])
        #result_values = df.loc[df[search_column].isin(search_values), return_column].to_list()
        result_series = self.df.set_index(search_column).reindex(search_values)[return_column]
        return result_series.to_list()
        #return result_values


        
if __name__ == "__main__":
    hgnc = CSVLoader(name="HGNC")
    hgnc_id = hgnc.get_value("symbol", "A1BG", "hgnc_id")
    print(hgnc_id)

    hgnc_ids = hgnc.get_values("symbol", ["A1BG", "BRCA1"], "hgnc_id")
    print(hgnc_ids)
