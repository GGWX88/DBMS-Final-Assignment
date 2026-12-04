import chromadb
import ast
import json

client = chromadb.PersistentClient(path=".")

collection = None

menu_main = """
┌──────────────────────────────────────────┐
│                   MENU                   │
├──────────────────────────────────────────┤
│ 1. Create a New Collection               │
│ 2. Select an Existing Collection         │
│                                          │
│ e. Exit                                  │
└──────────────────────────────────────────┘

"""

menu_choose_collection_top_half =   """
┌──────────────────────────────────────────┐
│      Select an Existing Collection       │
├──────────────────────────────────────────┤"""

menu_choose_collection_bottom_half = (
"│                                          │\n"
"│ e. Exit                                  │\n"
"└──────────────────────────────────────────┘\n\n"
)


menu_existing_collection =  """
┌────────────────────────────┐
│         Operations         │
├────────────────────────────┤
│ 1. Add data                │
│ 2. Update data             │
│ 3. Delete data             │
│ 4. Submit Query            │
│                            │
│ e. Exit                    │
└────────────────────────────┘

"""


def add_data(collection):
    while (True):
        ids_input = None
        documents_input = None
        metadatas_input = None
        print("\nAdd data: Press 'e' to return.\n")
        try:
            print("IDs (ex: [\"id1\", \"id2\", ...]) ")
            ids_input = input("> ")
            if ids_input == 'e':
                return
            ids_input = ast.literal_eval(ids_input)
            print("Documents (ex: [\"lorem ipsum\", \"do2\", ...])")
            documents_input = input("> ")
            if documents_input == 'e':
                return
            documents_input = ast.literal_eval(documents_input)
            print("Metadatas (ex: [{\"field1\": xx, ...}, {\"field2\": yy, ...}, ...])")
            metadatas_input = input("> ")
            if metadatas_input == 'e':
                return
            metadatas_input = json.loads(metadatas_input)
            collection.add(
                ids=ids_input,
                documents=documents_input,
                metadatas=metadatas_input,
            )
            print("Success: Entry/Entries added to collection.")

        except:
            print("ERROR: Invalid input, please try again.\n")
            


def update_data(collection):
    while (True):
        ids_input = None
        documents_input = None
        metadatas_input = None
        print("\nUpdate data: Press 'e' to return.\n")
        try:
            print("IDs (ex: [\"id1\", \"id2\", ...]) ")
            ids_input = input("> ")
            if ids_input == 'e':
                return
            ids_input = ast.literal_eval(ids_input)
            args = {"ids": ids_input}

            print("Documents (ex: [\"lorem ipsum\", \"do2\", ...], or - for none)")
            documents_input = input("> ")
            if documents_input == 'e':
                return
            if documents_input != '-':
                documents_input = ast.literal_eval(documents_input)
                args["documents"] = documents_input

            print("Metadatas (ex: [{\"field1\": xx, ...}, {\"field2\": yy, ...}, ...], or - for none)")
            metadatas_input = input("> ")
            if metadatas_input == 'e':
                return
            if metadatas_input != '-':
                metadatas_input = json.loads(metadatas_input)
                args["metadatas"] = metadatas_input

            collection.update(**args)
            print("Success: Entry/Entries updated.")

        except:
            print("ERROR: Invalid input, please try again.\n")


def delete_data(collection):
    while (True):
        try:
            print("\nDelete data: Press 'e' to return.\n")
            print("IDs (ex: [\"id1\", \"id2\", ...])    : ")
            ids_input = input("> ")
            if ids_input == 'e':
                return
            ids_input = ast.literal_eval(ids_input)
            
            collection.delete(
                ids=ids_input,
            )
        except:
            print("ERROR: Invalid input, please try again.\n")

def submit_query(collection):
    while (True):
        print("\nWhat would you like to find today? (Press 'e' to return)")
        query_input = input("> ")
        if query_input == 'e':
            return
        query_input = [query_input]

        results = collection.query(
            query_texts=query_input,
            n_results=10
        )

        num_of_results = len(results["ids"][0])
        if num_of_results == 0:
            print("ERROR: No results found.")
        else:
            # Print result header
            results_header = "│ Results: " + str(num_of_results) + " │"
            length_of_border = len(results_header) - 2
            print("\n┌", end="")
            for i in range(length_of_border):
                print("─", end="")
            print("┐\n" + results_header + "\n└", end="")
            for i in range(length_of_border):
                print("─", end="")
            print("┘")

            # Print results (from highest to lowest similarity)
            """ 
            Distance range: 0.0 to 2.0
            - Benchmark:
                - 0.0 (identical)
                - 1.0 (unrelated)
                - 2.0 (exact opposite)
            """
            for each in range(num_of_results):
                print("[" + str(round(max(0.000, results["distances"][0][each - 0]), 4)) + "] " + results["documents"][0][each - 0])


def existing_collections():
    global collection

    while (True):
        # Retrieve all existing collections
        all_collections = client.list_collections()

        # If no collections found
        if not all_collections:
            print("\nERROR: No existing collections found.\n")
            return

        # Print "Choose Collection" interface
        print(menu_choose_collection_top_half)
        count = 0
        for each in all_collections:
            count = count + 1
            collection_string = str(count) + ". " + each.name
            padding = 41 - len(collection_string)
            print("│ " + collection_string, end="")
            for each_space in range(padding):
                print(" ", end="")
            print("│")
        print(menu_choose_collection_bottom_half + "Choice")

        # Accept user input
        choice = input("> ")
        if choice == 'e':
            return

        # Retrieve collection
        collection = client.get_collection(name=all_collections[int(choice) - 1].name)

        while (True):
            # Print interface for selecting CRUD operations
            print(menu_existing_collection + "Choice")

            # Accept user input
            choice = input("> ")
            if choice == 'e':
                break
            match choice:
                case '1':
                    add_data(collection)
                case '2':
                    update_data(collection)
                case '3':
                    delete_data(collection)
                case '4':
                    submit_query(collection)



def create_collection():
    while (True):
        print("What is your new collection called? (Rress 'e' to return)")
        collection_name = input("> ")

        if collection_name == 'e':
            return

        try:
            collection = client.create_collection(
                name=collection_name,
                embedding_function=chromadb.utils.embedding_functions.DefaultEmbeddingFunction(),
                metadata={
                    "hnsw:space":"cosine"
                    # more shit?
                },
            )
            print("\nSuccess: Collection created.\n")
        except:
            print("ERROR: Collection could not be created.")


def main():
    while (True):
        print(menu_main + "Choice")

        # Accept user input
        choice = input("> ")
        match choice:
            case '1':
                create_collection()
            case '2':
                existing_collections()
            case 'e':
                return


if __name__ == "__main__":
    main()
