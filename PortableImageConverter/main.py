import os
import subprocess


def convert_raw_to_jpg_and_consume_source(
    input_raw_path, output_jpg_path, adobe_dng_cli, exiftool_executable
):
    """Converts a single RAW format file to its exact full-size, camera-colored JPEG
    using local portable binaries, then deletes the original source file.
    """

    base_dir = os.path.dirname(input_raw_path) or "."
    base_name = os.path.splitext(os.path.basename(input_raw_path))[0]

    temp_dng_name = f"{base_name}_temp_conversion.dng"
    temp_dng_path = os.path.join(base_dir, temp_dng_name)

    # Step 1: Execute standard lossless DNG wrap to stabilize the raw header

    dng_cmd = [
        adobe_dng_cli,
        "-c",
        "-p2",  # Instructs Adobe to embed a full-size preview block
        "-fl",
        "-o",
        temp_dng_name,
        input_raw_path,
    ]

    success = False
    try:
        print(f"Normalizing RAW data map for: {base_name}")
        subprocess.run(dng_cmd, check=True, stdout=subprocess.PIPE)

        if not os.path.exists(temp_dng_path):
            raise FileNotFoundError("DNG construction pipeline timed out.")

        # Step 2: Extract the absolute maximum embedded image data block
        extract_cmd = [
            exiftool_executable,
            "-b",
            "-JpgFromRaw",
            "-PreviewImage",
            temp_dng_path,
        ]



        with open(output_jpg_path, "wb") as out_file:

            subprocess.run(extract_cmd, stdout=out_file, check=True)



        print(f"✓ Success! Perfect JPG created at: {output_jpg_path}")

        success = True



    except subprocess.CalledProcessError as e:

        print(f"✗ Extraction failed for {base_name}. Error: {e}")

        success = False



    finally:

        # Step 3: Global Data Cleanup

        if os.path.exists(temp_dng_path):

            os.remove(temp_dng_path)



        # Consume the original raw file only if the output JPEG was fully generated

        if success and os.path.exists(input_raw_path):

            os.remove(input_raw_path)

            print(f"Cleanup: Consumed source raw file ({input_raw_path})")



    return success





def process_root_folder_recursively(root_folder_path):

    """Walks through the root folder and all its subfolders, converting all



    detected raw files into JPEGs iteratively.

    """

    if not os.path.exists(root_folder_path):

        raise FileNotFoundError(f"Root folder not found: {root_folder_path}")



    # Establish relative directory boundaries to locate your portable tools

    script_dir = os.path.dirname(os.path.abspath(__file__))

    adobe_dng_cli = os.path.join(

        script_dir, "adobe_bin", "Adobe DNG Converter.exe"

    )

    exiftool_executable = os.path.join(script_dir, "exiftool.exe")



    # Validate binaries exist once before starting the massive folder loop

    if not os.path.exists(adobe_dng_cli) or not os.path.exists(

        exiftool_executable

    ):

        raise FileNotFoundError(

            "Required portable binaries are missing from the script folder structure."

        )



    # Define the raw files we want to process (excluding the video outliers)

    RAW_EXTENSIONS = (

        ".3fr",

        ".ari",

        ".arw",

        ".bay",

        ".cap",

        ".ce1",

        ".ce2",

        ".cr2",

        ".cr3",

        ".crw",

        ".cs1",

        ".dcr",

        ".dcs",

        ".dng",

        ".drf",

        ".erf",

        ".fff",

        ".gpr",

        ".iiq",

        ".k25",

        ".kdc",

        ".mdc",

        ".mef",

        ".mfw",

        ".mos",

        ".mrw",

        ".nef",

        ".nrw",

        ".orf",

        ".pef",

        ".ptx",

        ".pxn",

        ".raf",

        ".raw",

        ".rw2",

        ".rwl",

        ".rwz",

        ".sr2",

        ".srf",

        ".srw",

        ".x3f",

    )



    print(f"--- Starting Recursive Scan on: {root_folder_path} ---")



    # os.walk automatically and deeply searches every subfolder

    for current_dir, subfolders, files in os.walk(root_folder_path):

        for file in files:

            file_ext = os.path.splitext(file)[1].lower()



            if file_ext in RAW_EXTENSIONS:

                # Build the complete pathing links

                full_raw_path = os.path.join(current_dir, file)

                full_jpg_path = os.path.splitext(full_raw_path)[0] + ".jpg"



                # Run individual conversion element

                convert_raw_to_jpg_and_consume_source(

                    input_raw_path=full_raw_path,

                    output_jpg_path=full_jpg_path,

                    adobe_dng_cli=adobe_dng_cli,

                    exiftool_executable=exiftool_executable,

                )



    print("--- Recursive Processing Pipeline Finished Complete ---")





if __name__ == "__main__":

    # Point this to the master root directory holding all your subfolders

    target_root = r"C:\Users\HP\Downloads\Files Formats"



    process_root_folder_recursively(target_root)